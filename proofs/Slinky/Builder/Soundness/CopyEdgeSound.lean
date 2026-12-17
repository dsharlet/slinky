/-
Single copy-edge soundness (emitCopyEdge_step_sound).
-/

module

public import Slinky.Builder.Soundness.AfterWrite
public import Slinky.Builder.Soundness.CopyEdgeHelpers

@[expose] public section

namespace Slinky.Builder

/-! ### Generic Private Helpers -/

private abbrev CopyCurFrame (st curSt : RuntimeState) (dstBuf0 : BufferVal) : Prop :=
  curSt.sems = st.sems ∧ curSt.trace = st.trace ∧ curSt.nextTraceToken = st.nextTraceToken ∧
  curSt.heap.allocs.length = st.heap.allocs.length ∧
  Heap.SameOutside (dstBuf0.allocId?.toList) st.heap curSt.heap ∧
  ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
    ∃ a_c, curSt.heap.get? dstId = some a_c ∧
      a_c.dims = a₀.dims ∧ a_c.elemSize = a₀.elemSize ∧ a_c.storage = a₀.storage ∧ a_c.alive = a₀.alive ∧
      ∀ key, ¬ CellInWrittenRegion [dstBuf0] dstId a₀.dims key → a_c.cells key = a₀.cells key
private abbrev IsExtRoRoot (ctx : SimCtx) (sym : Var) : Prop :=
  sym ∈ ctx.spec.inputs ∨ ∃ rb, ctx.spec.findBuffer? sym = some rb ∧ rb.constant.isSome = true
private abbrev IsMutRoot (ctx : SimCtx) (sym : Var) : Prop :=
  sym ∉ ctx.spec.inputs ∧ ∀ rb, ctx.spec.findBuffer? sym = some rb → rb.constant.isNone = true
private abbrev SliceAllOk (fnEnv : PureExprEnv) (env : Env) (xs : List (Option Expr)) (c : Coord) : Bool :=
  (xs.zipIdx).all fun (sliceE?, d) => match sliceE? with
    | none => true | some e => match evalPureInt fnEnv env e with | .ok v => c.getD d 0 == v | .error _ => false
private abbrev AncRawBounds (ctx : SimCtx) (r : LoopRef) (env : Env) (sym : Var) (prod : Func) (x : Coord) : Prop :=
  ∀ r', ctx.spec.loops.Ancestor r' r → ctx.spec.loops.Ancestor r' (ctx.ap.resolved.computeAt prod.id) →
    ∀ box eBox, ctx.fp.rawBoundsAt r' sym = some box → evalPureBox ctx.opEnv.exprFns env box = .ok eBox → MathBuf.CoordInOptBox eBox x

section GenericHelpers
variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}

private theorem extRo_or_mut (ctx : SimCtx) (sym : Var) : IsExtRoRoot ctx sym ∨ IsMutRoot ctx sym := by
  by_cases hI : sym ∈ ctx.spec.inputs
  · exact Or.inl (Or.inl hI)
  · by_cases hC : ∃ rb, ctx.spec.findBuffer? sym = some rb ∧ rb.constant.isSome = true
    · exact Or.inl (Or.inr hC)
    · push Not at hC; exact Or.inr ⟨hI, fun rb hfb => by cases h0 : rb.constant <;> [rfl; exact absurd (by simp [h0]) (hC rb hfb)]⟩
private theorem mapM_evalPureInt_scope0
    (hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v) {es : List Expr} {vs : List Int}
    (hs : ∀ e ∈ es, ExprSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) e)
    (h : es.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok vs) : es.mapM (evalPureInt ctx.opEnv.exprFns env) = .ok vs := by
  rw [list_mapM_except_ok_iff] at h ⊢; exact ⟨h.1, fun i e v he hv => (evalPureInt_agreeOn_scope (hs e (List.mem_of_getElem? he)) hAg0).trans (h.2 i e v he hv)⟩
private theorem mapM_optEvalPureInt_scope0
    (hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v) {xs : List (Option Expr)} {vs : List (Option Int)}
    (hs : ∀ s? ∈ xs, ∀ e, s? = some e → ExprSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) e)
    (h : xs.mapM (fun s? => match s? with | none => (.ok none : Except EvalError (Option Int)) | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) = .ok vs) :
    xs.mapM (fun s? => match s? with | none => (.ok none : Except EvalError (Option Int)) | some e => (evalPureInt ctx.opEnv.exprFns env e).map some) = .ok vs := by
  rw [list_mapM_except_ok_iff] at h ⊢; refine ⟨h.1, fun i s? v hs? hv => ?_⟩
  cases s? with | none => exact h.2 i none v hs? hv | some e => simpa [evalPureInt_agreeOn_scope (hs _ (List.mem_of_getElem? hs?) e rfl) hAg0] using h.2 i (some e) v hs? hv
private theorem live_rootBuf_spec {b : BufferExpr} {info : LiveBufInfo}
    (hLP : LiveBufValid ctx r env live done st b info) (hMut : IsMutRoot ctx info.rootSym) :
    (∃ ri, live info.rootSym = some ri ∧ info.rootBuf = ri.sharedBuf) ∨
    (∃ (j : Nat) (ob : BufferVal), ctx.spec.outputs[j]? = some info.rootSym ∧ ctx.outBufs[j]? = some ob ∧ info.rootBuf = ob) := by
  cases hLP.hRoot with
  | internal _ ri _ h => exact Or.inl ⟨ri, h.live_root, h.rootBuf_eq⟩
  | extOut j ob h => exact Or.inr ⟨j, ob, h.output_at, h.outBuf_at, h.rootBuf_eq⟩
  | extIn _ _ h => exact absurd (List.mem_of_getElem? h.input_at) hMut.1
  | constBuf rb _ h => have := hMut.2 rb h.findBuffer; simp [h.constant_eq] at this
private theorem live_not_extOut (hInv : SimInv ctx r env live done st) {sym : Var} {ri : LiveBufInfo} {j : Nat}
    (hL : live sym = some ri) (hj : ctx.spec.outputs[j]? = some sym) : False :=
  let ⟨_, hfbR, hIntR, _⟩ := hInv.hLiveSound sym ri hL
  hIntR.notOutput ((findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfbR |>.2 ▸ List.mem_of_getElem? hj)
private theorem live_rootBuf_eq (hInv : SimInv ctx r env live done st) {b1 b2 : BufferExpr} {i1 i2 : LiveBufInfo}
    (hLP1 : LiveBufValid ctx r env live done st b1 i1) (hLP2 : LiveBufValid ctx r env live done st b2 i2)
    (hSym : i1.rootSym = i2.rootSym) (hMut : IsMutRoot ctx i1.rootSym) : i1.rootBuf = i2.rootBuf := by
  rcases live_rootBuf_spec hLP1 hMut with ⟨r1, hL1, hB1⟩ | ⟨j1, o1, hj1, ho1, hB1⟩ <;>
    rcases live_rootBuf_spec hLP2 (hSym ▸ hMut) with ⟨r2, hL2, hB2⟩ | ⟨j2, o2, hj2, ho2, hB2⟩
  · rw [hSym, hL2, Option.some.injEq] at hL1; subst r2; rw [hB1, hB2]
  · exact absurd (hSym ▸ hj2) (live_not_extOut hInv hL1)
  · exact absurd hj1 (live_not_extOut hInv (hSym ▸ hL2))
  · have hjEq := nodup_getElem?_inj (List.nodup_append.mp ctx.ha.resolved_valid.ext_nodup).2.1 (hSym ▸ hj1) hj2; subst hjEq
    rw [ho1, Option.some.injEq] at ho2; subst ho2; rw [hB1, hB2]
private theorem live_rootBuf_eq_extOut (hInv : SimInv ctx r env live done st) {b : BufferExpr} {info : LiveBufInfo}
    (hLP : LiveBufValid ctx r env live done st b info) {sym : Var} {j : Nat} {ob0 : BufferVal}
    (hSym : sym = info.rootSym) (hj : ctx.spec.outputs[j]? = some sym) (hob0 : ctx.outBufs[j]? = some ob0) : info.rootBuf = ob0 := by
  have hv := ctx.ha.resolved_valid
  have hMut : IsMutRoot ctx info.rootSym :=
    ⟨fun hIn => (List.nodup_append.mp hv.ext_nodup).2.2 sym (List.mem_append_right _ (hSym ▸ hIn)) sym (List.mem_of_getElem? hj) rfl,
     fun rb hfb => by obtain ⟨_, hfb', hCN, _⟩ := hv.outputs_valid sym (List.mem_of_getElem? hj); rw [← hSym, hfb', Option.some.injEq] at hfb; exact hfb ▸ hCN⟩
  rcases live_rootBuf_spec hLP hMut with ⟨_, hL, _⟩ | ⟨j', ob', hj', hob', hB⟩
  · exact absurd hj (live_not_extOut hInv (hSym ▸ hL))
  · have hjEq := nodup_getElem?_inj (List.nodup_append.mp hv.ext_nodup).2.1 (hSym ▸ hj') hj; subst hjEq; rw [hob0, Option.some.injEq] at hob'; rw [hB, hob']
private theorem scope0_inBox (hInv : SimInv ctx r env live done st) {b : BufferExpr} {prod : Func} {x : Coord}
    (hInt : IsInternalBuf ctx.spec b) (hProd : ctx.spec.findProducer? b.sym = some prod) (hInAnc : AncRawBounds ctx r env b.sym prod x)
    {box0 : BoxExpr} {eBox0 : List (Option Int × Option Int)}
    (hBox0 : ctx.ap.scopeBoundsAt 0 b.sym = some box0) (hEv0 : evalPureBox ctx.opEnv.exprFns ctx.sanEnv box0 = .ok eBox0) : MathBuf.CoordInOptBox eBox0 x := by
  have hv := ctx.ha.resolved_valid; obtain ⟨box0', hBox0', _, hSafe0, _⟩ := ctx.ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) b hInt.mem
  rw [hBox0, Option.some.injEq] at hBox0'; subst box0'
  exact hInAnc 0 (LoopNest.root_ancestor hv.tree_wf hInv.hr)
    (LoopNest.root_ancestor hv.tree_wf (hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.1)
    box0 eBox0 hBox0 ((evalPureBox_agreeOn_scope hSafe0 hInv.hAg0).trans hEv0)
private theorem read_internal_extRo (hInv : SimInv ctx r env live done st) {b : BufferExpr} {info : LiveBufInfo}
    {mb : MathBuf} {prod : Func} {x : Coord} (hInt : IsInternalBuf ctx.spec b) (hLP : LiveBufValid ctx r env live done st b info)
    (hVM : ctx.valMap b.sym = some mb) (hProd : ctx.spec.findProducer? b.sym = some prod)
    (hExtRo : IsExtRoRoot ctx info.rootSym) (hInAnc : AncRawBounds ctx r env b.sym prod x) : st.heap.readBuf info.fullBuf x = mb.data x := by
  obtain ⟨mbRoot, hmbRoot⟩ := ctx.valMap_some_of_used (hExtRo.elim Or.inl fun ⟨rb, hfrb, hC⟩ =>
    let hM := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfrb; Or.inr (Or.inr (Or.inl ⟨rb, hM.1, hM.2, hC⟩)))
  exact (hLP.readExtRo hInt hVM hmbRoot (ctx.extRoot_not_fwdPad (hLP.hRootSym ▸ hExtRo)) hExtRo).elim (fun h => h x)
    fun ⟨_, _, hBox0, hEv0, hOn0⟩ => hOn0 x (scope0_inBox hInv hInt hProd hInAnc hBox0 hEv0)
end GenericHelpers

/-! ### Bundled Copy-Edge Context & Per-Concern Helpers -/

private structure CopyEdgeData where
  ctx : SimCtx
  r : LoopRef
  env : Env
  live : LiveMap
  done : DonePred
  st : RuntimeState
  curSt : RuntimeState
  curSt' : RuntimeState
  sf : SanitizedFunc
  copyOp : Option CopyOpId
  isPadded : Bool
  o : FuncOutput
  sinp : SanitizedFuncInput
  padSym? : Option Var
  dstBuf0 : BufferVal
  obR : BoxExpr
  eobR : List (Option Int × Option Int)
  hInv : SimInv ctx r env live done st
  hsf : sf ∈ ctx.ap.sanFuncs
  hk : sf.orig.kind = .copy copyOp isPadded
  ho : sf.orig.outputs = [o]
  hComp : ctx.ap.resolved.computeAt sf.orig.id = r
  hNotElimO : ctx.al.isEliminatedProducer o.buffer = false
  hPre : PreFuncInputsDone ctx r env done sf.orig
  hsinp : sinp ∈ sf.inputs
  hPaddedCurEq : isPadded = true → curSt = st
  hPadSpec : match padSym? with | none => isPadded = false | some pv => isPadded = true ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧ pv = padInp.orig.buffer
  hObR : ctx.fp.curBoundsAt r o.buffer = some obR
  hEvObR : evalPureBox ctx.opEnv.exprFns env obR = .ok eobR
  hDstDom : ∀ c : Coord, dstBuf0.ContainsCoord c ↔ MathBuf.CoordInOptBox eobR c
  hDstProps : CopyDstProps ctx live o dstBuf0
  hCurFrame : CopyCurFrame st curSt dstBuf0
  S : CopyEdgeSetup ctx r env live st sf copyOp isPadded o sinp padSym? dstBuf0
  outCropBox : List (Option Int × Option Int)
  sliceVals : List (Option Int)
  srcFinalBuf : BufferVal
  dstAfterCropBuf : BufferVal
  dstFinalBuf : BufferVal
  hICSpec : if (!edgeInputCropImplied o dstBuf0.rank sinp.orig) then
      ∃ ib, evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok ib ∧ srcFinalBuf = S.srcBuf0.cropBuffer ib else srcFinalBuf = S.srcBuf0
  hEvOC : evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok outCropBox
  hOCSpec : if sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) then dstAfterCropBuf = dstBuf0.cropBuffer outCropBox
    else dstAfterCropBuf = dstBuf0 ∧ ∀ c, MathBuf.CoordInOptBox outCropBox c
  hEvOS : evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} sinp.outputSlice = .ok (sliceVals, {})
  hOSSpec : if sinp.outputSlice.any Option.isSome then dstFinalBuf = dstAfterCropBuf.sliceBuffer sliceVals
    else dstFinalBuf = dstAfterCropBuf ∧ sinp.outputSlice.all Option.isNone = true ∧ sliceVals = List.replicate sinp.outputSlice.length none
  hExec : execCopyStmt ctx.opEnv.exprFns (fun _ => true) env curSt srcFinalBuf
    (sinp.bounds.map fun iv => iv.min.getD (.const 0)) dstFinalBuf o.dims S.padBuf? = .ok curSt'

private abbrev SrcEvalAt (E : CopyEdgeData) (c cSrc : Coord) : Prop :=
  (E.sinp.bounds.map fun iv => iv.min.getD (.const 0)).mapM
    (evalPureInt E.ctx.opEnv.exprFns (bindOutputCoords E.env E.o.dims (dropSlicedCoords E.sinp.outputSlice c))) = .ok cSrc
private abbrev InCropRel (E : CopyEdgeData) (inCropBox : List (Option Int × Option Int)) (cSrc : Coord) : Prop :=
  if !edgeInputCropImplied E.o E.dstBuf0.rank E.sinp.orig then
    (∀ x, E.srcFinalBuf.ContainsCoord x ↔ E.S.srcBuf0.ContainsCoord x ∧ MathBuf.CoordInOptBox inCropBox x) ∧
    (∀ x, E.srcFinalBuf.ContainsCoord x → E.srcFinalBuf.backing = E.S.srcBuf0.backing ∧ E.curSt.heap.readBuf E.srcFinalBuf x = E.st.heap.readBuf E.S.srcBuf0 x)
  else E.srcFinalBuf = E.S.srcBuf0 ∧ MathBuf.CoordInOptBox inCropBox cSrc
private abbrev CellPostAt (E : CopyEdgeData) : Prop :=
  ∀ cF, E.dstFinalBuf.ContainsCoord cF →
    ∃ cSrc, (E.sinp.bounds.map fun iv => iv.min.getD (.const 0)).mapM
        (evalPureInt E.ctx.opEnv.exprFns (bindOutputCoords E.env E.o.dims (canonCoord E.dstFinalBuf.rank cF))) = .ok cSrc ∧
      CopyCellPost E.curSt E.curSt' E.srcFinalBuf E.dstFinalBuf E.S.padBuf? cF (canonCoord E.dstFinalBuf.rank cF) cSrc
private abbrev EdgePost (E : CopyEdgeData) (srcMB : MathBuf) (padMB? : Option MathBuf) (c : Coord) : Prop :=
  let ev := evalCopyInputAt E.ctx.opEnv.exprFns E.ctx.rootEnv E.o E.sinp.orig srcMB padMB? c
  match E.padSym? with
  | some _ => E.curSt'.heap.readBuf E.dstBuf0 c = ev
  | none =>
    (∀ v, ev = some v → E.curSt'.heap.readBuf E.dstBuf0 c = some v) ∧
    (ev = none → E.curSt'.heap.readBuf E.dstBuf0 c = E.curSt.heap.readBuf E.dstBuf0 c) ∧
    (E.o.buffer ∈ E.ctx.spec.outputs → SliceAllOk E.ctx.opEnv.exprFns E.env E.sinp.outputSlice c = true →
      (match evalPureBox E.ctx.opEnv.exprFns E.env E.sinp.outputCrop with | .ok box => MathBuf.coordInOptBox box c | .error _ => false) = true →
      edgeInputCropImplied E.o E.dstBuf0.rank E.sinp.toFuncInput = true → ev.isSome = true)

private theorem CopyEdgeData.evOCRoot (E : CopyEdgeData) :
    evalPureBox E.ctx.opEnv.exprFns E.ctx.rootEnv E.sinp.orig.outputCrop = .ok E.outCropBox := by
  rw [E.S.hInpP.orig_eq, ← E.S.hInpP.eval_outputCrop E.ctx.hSan, ← evalPureBox_agreeOn_scope E.S.hInpP.outputCrop_safe E.hInv.hAg0]; exact E.hEvOC

private theorem CopyEdgeData.paddedPlain (E : CopyEdgeData) (hIsPad : E.isPadded = true) :
    ∃ padInp, E.sf.inputs = [E.sinp, padInp] ∧ E.sf.orig.inputs = [E.sinp.orig, padInp.orig] ∧
      E.padSym? = some padInp.orig.buffer ∧ E.sinp.outputSlice.all Option.isNone = true ∧
      E.sinp.outputSlice.any Option.isSome = false ∧ E.sinp.orig.outputCrop.all isUnconstrainedInterval = true ∧
      (∀ bp, E.ctx.spec.findBuffer? padInp.orig.buffer = some bp → bp.dims.length ≤ E.dstBuf0.rank) := by
  have hPS := E.hPadSpec; cases hSym : E.padSym? with
  | none => simp [hSym, hIsPad] at hPS
  | some _ =>
    simp only [hSym] at hPS; obtain ⟨_, padInp, hInpsEq, rfl⟩ := hPS
    obtain ⟨srcI0, padI0, _, pb0, db0, hInps0, ho0, hSrcSl0, hSrcOC0, _, _, _, hfp0, hfd0, hPLeD⟩ :=
      (E.ctx.ha.resolved_valid.copy_struct E.sf.orig E.S.hSfP.orig_mem E.copyOp true (hIsPad ▸ E.hk)).2.2.1 rfl
    rw [E.ho, List.cons.injEq] at ho0; rcases ho0 with ⟨rfl, _⟩
    have hSrcEq := (E.S.hSfP.inputProps 0 E.sinp srcI0 (by simp [hInpsEq]) (by simp [hInps0])).orig_eq
    have hPadEq := (E.S.hSfP.inputProps 1 padInp padI0 (by simp [hInpsEq]) (by simp [hInps0])).orig_eq
    have hSlNone : E.sinp.outputSlice.all Option.isNone = true := List.all_eq_true.mpr fun s? hs? => by
      obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hs?; have hSh := E.S.hInpP.outputSlice_isSome d
      rw [List.getElem?_eq_getElem hd, hgd, ← E.S.hInpP.orig_eq, hSrcEq] at hSh
      cases hOD : srcI0.outputSlice[d]? with
      | none => rw [hOD] at hSh; cases s? <;> simp_all
      | some os? => have := List.all_eq_true.mp hSrcSl0 os? (List.mem_of_getElem? hOD); rw [hOD] at hSh; cases os? <;> cases s? <;> simp_all
    have hOSF : E.sinp.outputSlice.any Option.isSome = false := by
      cases hA : E.sinp.outputSlice.any Option.isSome with | false => rfl | true =>
      obtain ⟨x, hx, _⟩ := List.any_eq_true.mp hA; have := List.all_eq_true.mp hSlNone x hx; cases x <;> simp_all
    refine ⟨padInp, hInpsEq, by rw [hInps0, hSrcEq, hPadEq], rfl, hSlNone, hOSF, hSrcEq ▸ hSrcOC0, fun bp hfbp => ?_⟩
    rw [hPadEq, hfp0, Option.some.injEq] at hfbp; subst pb0; have hfd := E.S.hfbd; rw [hfd0, Option.some.injEq] at hfd; subst db0; rw [E.S.hDstRankEq]; exact hPLeD

private theorem CopyEdgeData.srcCropProps (E : CopyEdgeData)
    (hHasIC : (!edgeInputCropImplied E.o E.dstBuf0.rank E.sinp.orig) = true) :
    ∃ ib, evalPureBox E.ctx.opEnv.exprFns E.env E.sinp.inputCrop = .ok ib ∧ E.srcFinalBuf = E.S.srcBuf0.cropBuffer ib ∧
      (∀ x, E.srcFinalBuf.ContainsCoord x ↔ E.S.srcBuf0.ContainsCoord x ∧ MathBuf.CoordInOptBox ib x) ∧
      (∀ x, E.srcFinalBuf.ContainsCoord x → E.srcFinalBuf.backing = E.S.srcBuf0.backing ∧ ∀ h : Heap, h.readBuf E.srcFinalBuf x = h.readBuf E.S.srcBuf0 x) := by
  have hIC := E.hICSpec; simp only [hHasIC, ↓reduceIte] at hIC; obtain ⟨ib, hEvIB, hEq⟩ := hIC
  have hNotImp : edgeInputCropImplied E.o E.S.bd.dims.length E.sinp.orig = false := by
    rw [← E.S.hDstRankEq]; cases hE : edgeInputCropImplied E.o E.dstBuf0.rank E.sinp.orig <;> simp_all
  obtain ⟨_, _, hCont, hBkRd⟩ := srcBuf_cropBuffer_props E.hInv E.hsf E.hk E.ho E.S.hfbd E.hsinp
    (fun hP => let ⟨pI, hEqP, _⟩ := E.paddedPlain hP; ⟨pI, hEqP⟩) hNotImp E.S.hfbs E.S.hSrcRk E.S.hSrcCls hEvIB
  exact ⟨ib, hEvIB, hEq, hEq ▸ hCont, hEq ▸ hBkRd⟩

private theorem CopyEdgeData.dstInj (E : CopyEdgeData) {dstId : AllocId} {a₀ : Alloc}
    (hBk : E.dstBuf0.backing = .alloc dstId) (hG : E.st.heap.get? dstId = some a₀) : InjectiveStorage E.dstBuf0 a₀.dims := by
  have hv := E.ctx.ha.resolved_valid
  have hExtInit : ∀ {ob0 : BufferVal}, ob0 ∈ E.ctx.outBufs → ob0.backing = .alloc dstId →
      ∃ aInit, E.ctx.st₀.heap.get? dstId = some aInit ∧ a₀.dims = aInit.dims := fun {ob0} hMem hObBk => by
    have hL0 := E.ctx.outBuf_isLive₀ ob0 hMem dstId hObBk
    cases hg0 : E.ctx.st₀.heap.get? dstId with
    | none => simp [Heap.isLive, hg0] at hL0
    | some aInit => obtain ⟨aSt, hgSt, hD, _⟩ := E.hInv.hFrame.2 ob0 dstId aInit hMem hObBk hg0; rw [hgSt, Option.some.injEq] at hG; subst aSt; exact ⟨aInit, rfl, hD⟩
  rcases E.hDstProps with ⟨_, ob0, _, hob0, _, hBkC, _, _, _, hInj⟩ | ⟨b, info, hfb, _, hLv, hCurEq⟩
  · have hObBk := (hBkC.resolve_right (fun hN => by rw [hN] at hBk; cases hBk)).symm.trans hBk
    obtain ⟨aInit, hg0, hD⟩ := hExtInit (List.mem_of_getElem? hob0) hObBk; rw [hD]; exact hInj dstId aInit hObBk hg0
  · rw [hCurEq] at hBk ⊢; have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hLP := E.hInv.hLiveProps b info (hbM.2 ▸ hfb) hLv
    have hRB := (hLP.hCurBacking.resolve_right (fun hN => by rw [hN] at hBk; cases hBk)).symm.trans hBk
    have hDSt : a₀.dims = info.allocDims := by
      cases hLP.hRoot with
      | internal _ _ id' hIR =>
        have hRB' := hIR.rootBacking_eq; rw [hRB, BufBacking.alloc.injEq] at hRB'; subst id'
        obtain ⟨a', hg', _, hD', _⟩ := hIR.alloc_alive; rw [hg', Option.some.injEq] at hG; subst a'; exact hD'
      | extOut _ ob0 hOR =>
        have hObBk := hOR.rootBacking_eq.symm.trans hRB
        obtain ⟨a0, hg0, hD1⟩ := hExtInit (List.mem_of_getElem? hOR.outBuf_at) hObBk; exact hD1.trans (hOR.allocDims_eq dstId a0 hObBk hg0).symm
      | extIn _ _ hInR => exact absurd (hbM.2 ▸ hLP.hRootSym ▸ List.mem_of_getElem? hInR.input_at) E.S.hDstRootNotIn
      | constBuf _ _ hCR => have := hCR.rootBacking_eq; rw [hRB] at this; cases this
    have hProdB := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨E.S.hSfP.orig_mem, E.o, by simp [E.ho], hbM.2.symm⟩
    rw [hDSt]; exact (E.hInv.live_curBuf_nsa_and_inj (hbM.2 ▸ hfb) hLv hProdB E.hComp (hbM.2 ▸ E.hNotElimO)).2

/-- Derived properties of the peeled crop/slice view buffers. -/
private structure CopyViews (E : CopyEdgeData) : Prop where
  hSrcFinalBk : E.srcFinalBuf.backing = E.S.srcBuf0.backing ∨ E.srcFinalBuf.backing = .none
  hOCLen : E.outCropBox.length ≤ E.dstBuf0.rank
  hDACRk : E.dstAfterCropBuf.rank = E.dstBuf0.rank
  hDACCM : CoordMapInRange E.dstAfterCropBuf
  hDACCont : ∀ c, E.dstAfterCropBuf.ContainsCoord c ↔ E.dstBuf0.ContainsCoord c ∧ MathBuf.CoordInOptBox E.outCropBox c
  hDACMap : ∀ c, E.dstAfterCropBuf.ContainsCoord c → E.dstAfterCropBuf.backing = E.dstBuf0.backing ∧ E.dstAfterCropBuf.toAllocCoord c = E.dstBuf0.toAllocCoord c
  hDACInj : ∀ allocDims, InjectiveStorage E.dstBuf0 allocDims → InjectiveStorage E.dstAfterCropBuf allocDims
  hSVLen : E.sliceVals.length = E.sinp.outputSlice.length
  hSVGet : ∀ (i : Nat) oe ov, E.sinp.outputSlice[i]? = some oe → E.sliceVals[i]? = some ov →
    match oe, ov with | none, none => True | some e, some v => evalPureInt E.ctx.opEnv.exprFns E.env e = Except.ok v | _, _ => False
  hSVShape : ∀ (d : Nat), (E.sinp.outputSlice[d]?.bind id).isSome = (E.sliceVals[d]?.bind id).isSome
  hSVLenLe : E.sliceVals.length ≤ E.dstAfterCropBuf.rank
  hODimsLeFinal : E.o.dims.length ≤ E.dstFinalBuf.rank
  hDFBkCases : E.dstFinalBuf.backing = E.dstBuf0.backing ∨ E.dstFinalBuf.backing = .none
  hDFNb : NonBroadcast E.dstFinalBuf
  hDFCM : CoordMapInRange E.dstFinalBuf
  hDFAlloc : ∀ dstId, E.dstFinalBuf.backing = .alloc dstId →
    E.dstAfterCropBuf.backing = .alloc dstId ∧ (∀ d v, E.sliceVals[d]? = some (some v) → (E.dstAfterCropBuf.dim d).Contains v) ∧
    (∀ c, E.dstFinalBuf.ContainsCoord c →
      E.dstFinalBuf.toAllocCoord c = E.dstAfterCropBuf.toAllocCoord (if E.sinp.outputSlice.any Option.isSome then insertSlicedCoords E.sliceVals c else c) ∧
      E.dstAfterCropBuf.ContainsCoord (if E.sinp.outputSlice.any Option.isSome then insertSlicedCoords E.sliceVals c else c)) ∧
    (∀ allocDims, InjectiveStorage E.dstAfterCropBuf allocDims → InjectiveStorage E.dstFinalBuf allocDims)

private theorem CopyEdgeData.views (E : CopyEdgeData) : CopyViews E := by
  have hSrcFinalBk : E.srcFinalBuf.backing = E.S.srcBuf0.backing ∨ E.srcFinalBuf.backing = .none := by
    have hIC := E.hICSpec; split at hIC
    · obtain ⟨ib, _, hEq⟩ := hIC; exact hEq ▸ cropBuffer_backing_cases E.S.srcBuf0 ib
    · exact Or.inl (congrArg BufferVal.backing hIC)
  have hOCLen : E.outCropBox.length ≤ E.dstBuf0.rank := by
    have := (evalPureBox_getElem?_ok E.hEvOC).1; have := (E.S.hInOutValid E.sinp.orig E.S.hSinpMemOrig).1
    have hL := E.S.hInpP.outputCrop_len; rw [← E.S.hInpP.orig_eq] at hL; have := E.S.hDstRankEq; omega
  have hDAC : E.dstAfterCropBuf.rank = E.dstBuf0.rank ∧ NonBroadcast E.dstAfterCropBuf ∧ CoordMapInRange E.dstAfterCropBuf ∧
      (E.dstAfterCropBuf.backing = E.dstBuf0.backing ∨ E.dstAfterCropBuf.backing = .none) ∧
      (∀ c, E.dstAfterCropBuf.ContainsCoord c ↔ E.dstBuf0.ContainsCoord c ∧ MathBuf.CoordInOptBox E.outCropBox c) ∧
      (∀ c, E.dstAfterCropBuf.ContainsCoord c → E.dstAfterCropBuf.backing = E.dstBuf0.backing ∧ E.dstAfterCropBuf.toAllocCoord c = E.dstBuf0.toAllocCoord c) ∧
      (∀ allocDims, InjectiveStorage E.dstBuf0 allocDims → InjectiveStorage E.dstAfterCropBuf allocDims) := by
    have hOC := E.hOCSpec; split at hOC
    · rw [hOC]
      obtain ⟨hContC, hBkC⟩ := cropBuffer_containsCoord_and_backing hOCLen fun d _ _ hgd _ => by
        have hd : d < E.dstBuf0.dims.length := by have := (List.getElem?_eq_some_iff.mp hgd).1; unfold BufferVal.rank at hOCLen; omega
        unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd]; exact E.S.hDstNb _ (List.getElem_mem hd)
      exact ⟨cropBuffer_rank .., cropBuffer_nonBroadcast E.S.hDstNb _, coordMapInRange_cropBuffer E.S.hDstCM _,
        cropBuffer_backing_cases .., hContC, fun c hc => ⟨hBkC c hc, by unfold BufferVal.toAllocCoord; rw [cropBuffer_coordMap]⟩,
        fun _ hInj => injectiveStorage_cropBuffer hInj E.S.hDstNb _ hOCLen⟩
    · rcases hOC with ⟨hEq, hAllC⟩; rw [hEq]
      exact ⟨rfl, E.S.hDstNb, E.S.hDstCM, Or.inl rfl, fun c => by simp [hAllC c], fun _ _ => ⟨rfl, rfl⟩, fun _ h => h⟩
  obtain ⟨hDACRk, hDACNb, hDACCM, hDACBkC, hDACCont, hDACMap, hDACInj⟩ := hDAC
  obtain ⟨hSVLen, hSVGet⟩ := (evalOptIntExprList_getElem_iff E.S.hInpP.outputSlice_safe.1).mp E.hEvOS
  have hSVShape : ∀ d : Nat, (E.sinp.outputSlice[d]?.bind id).isSome = (E.sliceVals[d]?.bind id).isSome := fun d => by
    by_cases hd : d < E.sinp.outputSlice.length
    · have hG := hSVGet d _ _ (List.getElem?_eq_getElem hd) (List.getElem?_eq_getElem (by omega))
      rw [List.getElem?_eq_getElem hd, List.getElem?_eq_getElem (by omega)]; cases h1 : E.sinp.outputSlice[d] <;> cases h2 : E.sliceVals[d] <;> simp_all
    · simp [List.getElem?_eq_none (by omega : E.sinp.outputSlice.length ≤ d), List.getElem?_eq_none (by omega : E.sliceVals.length ≤ d)]
  have hSVLenLe : E.sliceVals.length ≤ E.dstAfterCropBuf.rank := by
    have := (E.S.hInOutValid E.sinp.orig E.S.hSinpMemOrig).2.1; have hL := E.S.hInpP.outputSlice_len
    rw [← E.S.hInpP.orig_eq] at hL; have := E.S.hDstRankEq; omega
  have hBnd := unslicedDim_bound_rank (by omega : E.sinp.outputSlice.length ≤ E.dstAfterCropBuf.rank) fun d hd => by
    rw [unslicedDim_eq_of_isSome_eq (E.S.hInpP.orig_eq ▸ E.S.hInpP.outputSlice_len)
      (fun i => E.S.hInpP.orig_eq ▸ E.S.hInpP.outputSlice_isSome i) d, hDACRk, E.S.hDstRankEq]
    exact (E.S.hInOutValid E.sinp.orig E.S.hSinpMemOrig).2.2 d hd
  have hOS := E.hOSSpec; split at hOS
  · rename_i hOST; obtain ⟨hSlCM, hSlNb, hSlBk, hSlMap, hSlCont⟩ := sliceBuffer_props hSVLenLe hDACCM
    refine ⟨hSrcFinalBk, hOCLen, hDACRk, hDACCM, hDACCont, hDACMap, hDACInj, hSVLen, hSVGet, hSVShape, hSVLenLe,
      by rw [hOS, sliceBuffer_rank hSVLenLe, ← filter_isSome_length_eq E.sinp.outputSlice E.sliceVals hSVLen.symm hSVShape]; exact hBnd,
      by rw [hOS]; split at hSlBk <;> [exact hDACBkC.elim (fun h => Or.inl (hSlBk.trans h)) (fun h => Or.inr (hSlBk.trans h)); exact Or.inr hSlBk],
      hOS ▸ hSlNb hDACNb, hOS ▸ hSlCM, fun dstId hBkId => ?_⟩
    rw [hOS] at hBkId ⊢; split at hSlBk
    · rename_i hAllOk
      have hSlDimOk : ∀ d v, E.sliceVals[d]? = some (some v) → (E.dstAfterCropBuf.dim d).Contains v := fun d v hdv =>
        (DimVal.contains_iff _ _).mp (List.all_eq_true.mp hAllOk (some v, d) (by
          have hdLt := (List.getElem?_eq_some_iff.mp hdv).1; rw [List.mem_iff_getElem]
          exact ⟨d, by simp [hdLt], by simp [Option.some.inj ((List.getElem?_eq_getElem hdLt).symm.trans hdv)]⟩))
      exact ⟨hSlBk.symm.trans hBkId, hSlDimOk, fun c hc => ⟨by simp [hOST, hSlMap c], by simp [hOST]; exact (hSlCont c).mp ⟨hc, hSlDimOk⟩⟩,
        fun _ hInj => injectiveStorage_sliceBuffer hSVLenLe hDACCM hInj hSlDimOk⟩
    · rw [hSlBk] at hBkId; cases hBkId
  · rename_i hOSN; rcases hOS with ⟨hEq, _, hRep⟩
    exact ⟨hSrcFinalBk, hOCLen, hDACRk, hDACCM, hDACCont, hDACMap, hDACInj, hSVLen, hSVGet, hSVShape, hSVLenLe,
      by rw [hEq]; omega, hEq ▸ hDACBkC, hEq ▸ hDACNb, hEq ▸ hDACCM, fun _ hBkId => ⟨hEq ▸ hBkId,
        fun d v hdv => by rw [hRep, List.getElem?_replicate] at hdv; split at hdv <;> simp at hdv,
        fun c hc => by simp [hEq, Bool.eq_false_iff.mpr hOSN, hEq ▸ hc], fun _ h => hEq ▸ h⟩⟩

private theorem CopyViews.sliceOkIff {E : CopyEdgeData} (V : CopyViews E) (c : Coord) :
    SliceAllOk E.ctx.opEnv.exprFns E.env E.sinp.outputSlice c = true ↔ ∀ d v, E.sliceVals[d]? = some (some v) → c.getD d 0 = v := by
  rw [SliceAllOk, List.all_eq_true]; constructor
  · intro hall d v hdv
    have hdS : d < E.sinp.outputSlice.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; have := V.hSVLen; omega
    have hG := V.hSVGet d _ (some v) (List.getElem?_eq_getElem hdS) hdv
    cases h1 : E.sinp.outputSlice[d] with | none => simp [h1] at hG | some e =>
    rw [h1] at hG; simpa [hG] using hall (some e, d) (by rw [List.mem_iff_getElem]; exact ⟨d, by simp [hdS], by simp [h1]⟩)
  · intro hMatch ⟨sliceE?, d⟩ hp
    obtain ⟨idx, hidx, hgp⟩ := List.getElem_of_mem hp; have hidxS : idx < E.sinp.outputSlice.length := by simpa using hidx
    rw [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at hgp; rcases hgp with ⟨hE, rfl⟩
    cases sliceE? with | none => rfl | some e =>
    have hdV : idx < E.sliceVals.length := by have := V.hSVLen; omega
    have hG := V.hSVGet idx (some e) E.sliceVals[idx] (by rw [List.getElem?_eq_getElem hidxS, hE]) (List.getElem?_eq_getElem hdV)
    cases h2 : E.sliceVals[idx] with | none => simp [h2] at hG | some v => rw [h2] at hG; simpa [hG] using hMatch idx v (by rw [List.getElem?_eq_getElem hdV, h2])

private theorem CopyViews.dfHit {E : CopyEdgeData} (V : CopyViews E) {c : Coord} {dstId : AllocId}
    (hc0 : E.dstBuf0.ContainsCoord c) (hcOC : MathBuf.CoordInOptBox E.outCropBox c)
    (hcSl : ∀ d v, E.sliceVals[d]? = some (some v) → c.getD d 0 = v) (hDstBk : E.dstBuf0.backing = .alloc dstId) :
    let cSub := if E.sinp.outputSlice.any Option.isSome then dropSlicedCoords E.sinp.outputSlice c else c
    E.dstFinalBuf.backing = .alloc dstId ∧ E.dstFinalBuf.ContainsCoord cSub ∧ E.dstFinalBuf.toAllocCoord cSub = E.dstBuf0.toAllocCoord c := by
  intro cSub; have hcDAC := (V.hDACCont c).mpr ⟨hc0, hcOC⟩; have hDACBk := (V.hDACMap c hcDAC).1.trans hDstBk
  have hOS := E.hOSSpec; split at hOS
  · rename_i hOST; rw [hOS]; obtain ⟨_, _, hSlBk, hSlMap, hSlCont⟩ := sliceBuffer_props V.hSVLenLe V.hDACCM
    have hAllOk : (E.sliceVals.zipIdx).all (fun (v?, d) => match v? with | some v => (E.dstAfterCropBuf.dim d).contains v | none => true) = true :=
      List.all_eq_true.mpr fun ⟨v?, d⟩ hp => by
        obtain ⟨idx, hidx, hgp⟩ := List.getElem_of_mem hp; have hidxV : idx < E.sliceVals.length := by simpa using hidx
        rw [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at hgp; rcases hgp with ⟨hvEq, rfl⟩
        cases v? with | none => rfl | some v =>
        have hdLt : idx < E.dstAfterCropBuf.dims.length := by have := V.hSVLenLe; unfold BufferVal.rank at this; omega
        rw [DimVal.contains_iff, ← hcSl idx v (by rw [List.getElem?_eq_getElem hidxV, hvEq])]
        simpa [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdLt] using hcDAC idx _ (List.getElem?_eq_getElem hdLt)
    have hSlBkEq : (E.dstAfterCropBuf.sliceBuffer E.sliceVals).backing = E.dstAfterCropBuf.backing := by split at hSlBk <;> [exact hSlBk; exact absurd hAllOk ‹_›]
    have hInsAg : ∀ d < E.dstAfterCropBuf.rank, (insertSlicedCoords E.sliceVals cSub).getD d 0 = c.getD d 0 := fun d _ => by
      simpa [cSub, hOST] using insertSlicedCoords_dropSlicedCoords_getD E.sinp.outputSlice E.sliceVals c V.hSVLen.symm V.hSVShape hcSl d
    exact ⟨hSlBkEq.trans hDACBk, ((hSlCont cSub).mpr ((ContainsCoord_congr _ hInsAg).mpr hcDAC)).1,
      by rw [hSlMap cSub, toAllocCoord_congr V.hDACCM hInsAg]; exact (V.hDACMap c hcDAC).2⟩
  · rename_i hOSN; rw [hOS.1]; simp only [cSub, Bool.eq_false_iff.mpr hOSN, Bool.false_eq_true, ↓reduceIte]; exact ⟨hDACBk, hcDAC, (V.hDACMap c hcDAC).2⟩

/-- Aliased padded-source coordinate identity required by `execCopyStmt_aliased_sound`. -/
private theorem CopyEdgeData.srcAliasedOk (E : CopyEdgeData) (V : CopyViews E)
    {dstId : AllocId} (aDims : List DimVal) (hDstBk : E.dstBuf0.backing = .alloc dstId) (hDFBk : E.dstFinalBuf.backing = .alloc dstId) :
    E.srcFinalBuf.backing ≠ .alloc dstId ∨ (E.srcFinalBuf.backing = .alloc dstId ∧
      ∀ c cSrc, E.dstFinalBuf.ContainsCoord c →
        (E.sinp.bounds.map fun iv => iv.min.getD (.const 0)).mapM
          (evalPureInt E.ctx.opEnv.exprFns (bindOutputCoords E.env E.o.dims (canonCoord E.dstFinalBuf.rank c))) = .ok cSrc →
        E.srcFinalBuf.ContainsCoord cSrc → foldCoord aDims (E.srcFinalBuf.toAllocCoord cSrc) = foldCoord aDims (E.dstFinalBuf.toAllocCoord c)) := by
  have hv := E.ctx.ha.resolved_valid
  by_cases hSameBk : E.srcFinalBuf.backing = .alloc dstId
  · rcases E.S.hSrcRootOrAliasedPad with hNeRoot | ⟨hIsPad, cE, pE, trE, hMemE, hCopyE, hPadE⟩
    · exact False.elim (V.hSrcFinalBk.elim
        (fun hEq => E.S.hBufDisjOfRootNe E.sinp.orig E.S.srcBuf0 E.S.bs E.S.hfbs hNeRoot E.S.hSrcCls dstId hDstBk (hEq.symm.trans hSameBk))
        (fun hNone => by rw [hNone] at hSameBk; cases hSameBk))
    · right; refine ⟨hSameBk, fun c cSrc hcDF hSrcEv hcSF => congrArg (foldCoord aDims) ?_⟩
      obtain ⟨padInp, hInpsEq, _, hPadSymEq, hSinpSlNone, hOSF, _, _⟩ := E.paddedPlain hIsPad
      have hDFMapEq : E.dstFinalBuf.toAllocCoord c = E.dstBuf0.toAllocCoord c ∧ E.dstBuf0.ContainsCoord c ∧ E.dstFinalBuf.rank = E.dstBuf0.rank := by
        obtain ⟨_, _, hDFM, _⟩ := V.hDFAlloc dstId hDFBk; obtain ⟨hM1, hcDAC⟩ := hDFM c hcDF
        have hOS := E.hOSSpec; simp only [hOSF, Bool.false_eq_true, ↓reduceIte] at hM1 hcDAC hOS
        exact ⟨hM1.trans (V.hDACMap c hcDAC).2, ((V.hDACCont c).mp hcDAC).1, hOS.1 ▸ V.hDACRk⟩
      have hSFMapEq : E.srcFinalBuf.toAllocCoord cSrc = E.S.srcBuf0.toAllocCoord cSrc ∧ E.S.srcBuf0.ContainsCoord cSrc := by
        by_cases hHasIC : (!edgeInputCropImplied E.o E.dstBuf0.rank E.sinp.orig) = true
        · obtain ⟨_, _, hEq, hContIB, _⟩ := E.srcCropProps hHasIC
          exact ⟨by rw [hEq]; unfold BufferVal.toAllocCoord; rw [cropBuffer_coordMap], ((hContIB cSrc).mp hcSF).1⟩
        · have hIC := E.hICSpec; simp only [hHasIC, Bool.false_eq_true, ↓reduceIte] at hIC; exact ⟨congrArg (fun b => b.toAllocCoord cSrc) hIC, hIC ▸ hcSF⟩
      rw [hSFMapEq.1, hDFMapEq.1]
      obtain ⟨chE, paE, sfE, sinpE, _, hChF, hPaF, hSfFindE, hOutsE, hInpE, ep⟩ := (E.ctx.hal.edges_valid cE pE trE hMemE).unpack
      have hSfEq := findSanFunc?_eq_of_mem E.ctx.ha E.hsf (hCopyE ▸ hSfFindE); subst sfE; rw [E.ho, List.cons.injEq] at hOutsE; rcases hOutsE with ⟨rfl, _⟩
      have hSinpEEq : sinpE = E.sinp := by
        rw [hInpsEq] at hInpE; rcases hiE : trE.inputIdx with _ | _ | _ <;> simp [hiE] at hInpE
        · exact hInpE.symm
        · subst sinpE; have hRE := (E.ctx.hal.acyclic cE pE trE hMemE).2; have hPadNe := E.S.hPadRootNe padInp.orig.buffer hPadSymEq
          cases htf : trE.isForward <;> [exact absurd (ep.bwd_sinp_buf htf ▸ ep.bwd_out_buf htf ▸ hRE) hPadNe;
            exact absurd (ep.fwd_sinp_buf htf ▸ ep.fwd_out_buf htf ▸ hRE.symm) hPadNe]
      subst sinpE
      have hSrcMapM : E.sinp.bounds.mapM (fun iv => match iv.min with
          | some e => evalPureInt E.ctx.opEnv.exprFns (bindOutputCoords E.env E.o.dims (canonCoord E.dstFinalBuf.rank c)) e | none => .error .outOfBounds) = .ok cSrc := by
        rw [list_mapM_map_except, list_mapM_except_ok_iff] at hSrcEv; rw [list_mapM_except_ok_iff]
        exact ⟨hSrcEv.1, fun i iv v hiv hv => by obtain ⟨e, hm, _⟩ := (E.S.hSfP.copyProps E.copyOp E.isPadded E.hk).point_bounds E.sinp E.hsinp iv (List.mem_of_getElem? hiv); simpa [hm] using hSrcEv.2 i iv v hiv hv⟩
      have hSrcInt : ∀ {n : BufferNode} {v : Var}, E.ctx.al.folded.base.findNode? v = some n → E.sinp.orig.buffer = v →
          n.isInput = false → n.isConstant = false → ∃ infoS, E.live E.S.bs.sym = some infoS ∧ E.S.srcBuf0 = infoS.fullBuf := fun {n v} hNF hVEq hNI hNC => by
        rcases E.S.hSrcCls with ⟨kI, hkI', _⟩ | ⟨cb, hcb, _⟩ | ⟨_, infoS, hLvS, hFullEq⟩
        · have hT := (findNode?_basic E.ctx.hf hNF).isInput_eq; rw [← hVEq, decide_eq_true_eq.mpr (List.mem_of_getElem? hkI'), hNI] at hT; cases hT
        · have hT := (findNode?_basic E.ctx.hf hNF).isConstant_eq; rw [(E.ctx.ha.nodeValid E.S.hbsMem.1 (by rw [E.S.hbsMem.2, hVEq]; exact hNF)).expr_eq, hcb, hNC] at hT; simp at hT
        · exact ⟨infoS, hLvS, hFullEq⟩
      have hFinishInt : ∀ {bD infoD infoS}, E.ctx.spec.findBuffer? E.o.buffer = some bD → IsInternalBuf E.ctx.spec bD →
          E.live bD.sym = some infoD → E.dstBuf0 = infoD.curBuf → E.live E.S.bs.sym = some infoS → E.S.srcBuf0 = infoS.fullBuf →
          infoD.rootSym = infoS.rootSym → infoD.toRoot c = infoS.toRoot cSrc → E.S.srcBuf0.toAllocCoord cSrc = E.dstBuf0.toAllocCoord c :=
        fun {bD infoD infoS} hfbD hIntD hLvD hCurEq hLvS hFullEq hRSym hToR => by
          have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD
          have hLPD := E.hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD; have hLPS := E.hInv.hLiveProps E.S.bs infoS (E.S.hbsMem.2 ▸ E.S.hfbs) hLvS
          obtain ⟨_, hcFullD, hMapD⟩ := hLPD.hCurToFull c (hCurEq ▸ hDFMapEq.2.1); obtain ⟨_, _, hMapFRD⟩ := hLPD.hFullToRoot c hcFullD
          obtain ⟨_, _, hMapFRS⟩ := hLPS.hFullToRoot cSrc (hFullEq ▸ hSFMapEq.2)
          rw [hFullEq, hCurEq, hMapFRS, hMapD, hMapFRD, live_rootBuf_eq E.hInv hLPD hLPS hRSym (E.S.hDstRootMut bD infoD hfbD hIntD hLvD), hToR]
      have hEdgePar := (parentOf?_eq_some_iff E.ctx.hal.parentOf_nodup).mpr hMemE
      cases htf : trE.isForward with
      | true =>
        have hPEq := ep.fwd_sinp_buf htf; have hCEq := ep.fwd_out_buf htf; have hPadP := ep.paddedProps hPadE
        obtain ⟨infoS, hLvS, hFullEq⟩ := hSrcInt hPaF hPEq (hPadP.fwd_parent_notInput htf) (hPadP.fwd_parent_notConst htf)
        rcases E.hDstProps with ⟨_, _, hj, _⟩ | ⟨bD, infoD, hfbD, hIntD, hLvD, hCurEq⟩
        · have hT := (findNode?_basic E.ctx.hf hChF).isOutput_eq; rw [← hCEq, decide_eq_true_eq.mpr (List.mem_of_getElem? hj), ep.child_notOutput] at hT; cases hT
        · have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD
          have hLPD := E.hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD; have hLPS := E.hInv.hLiveProps E.S.bs infoS (E.S.hbsMem.2 ▸ E.S.hfbs) hLvS
          obtain ⟨_, offVals, sliceValsE, hpNode, hOffSan, hSlSan, hEdgeToRoot⟩ := (hLPD.hEdgeMap pE trE (by rw [hbMD.2, hCEq]; exact hEdgePar)).unpack
          rw [hpNode, Option.some.injEq] at hPaF; subst paE
          have hCSrcEq := Except.ok.inj (hSrcMapM.symm.trans (ep.coord_eq_fwd htf E.ctx.opEnv.exprFns E.env offVals sliceValsE
            (mapM_evalPureInt_scope0 E.hInv.hAg0 ep.offsets_safe hOffSan) (mapM_optEvalPureInt_scope0 E.hInv.hAg0 ep.outputSlice_safe hSlSan) _))
          have hMutD := hLPD.hMutable (E.S.hDstRootMut bD infoD hfbD hIntD hLvD).1 (E.S.hDstRootMut bD infoD hfbD hIntD hLvD).2
          refine hFinishInt hfbD hIntD hLvD hCurEq hLvS hFullEq (by rw [hLPD.hRootSym, hLPS.hRootSym, hbMD.2, E.S.hbsMem.2, hCEq, hPEq]; exact (E.ctx.hal.acyclic cE pE trE hMemE).2) ?_
          rw [hMutD.toRoot_congr c (canonCoord E.dstFinalBuf.rank c) fun d hd => (canonCoord_getD (by rw [hDFMapEq.2.2, hCurEq, hMutD.cur_rank]; exact hd) c).symm]
          rcases hEdgeToRoot with ⟨pInfo, hLvP, hEqP⟩ | ⟨hLvNone, _, _⟩
          · rw [← hPEq, ← E.S.hbsMem.2, hLvS, Option.some.injEq] at hLvP; subst pInfo; rw [hCSrcEq]; exact hEqP _
          · rw [← hPEq, ← E.S.hbsMem.2, hLvS] at hLvNone; cases hLvNone
      | false =>
        have hCEq := ep.bwd_sinp_buf htf; have hPEq := ep.bwd_out_buf htf
        obtain ⟨infoS, hLvS, hFullEq⟩ := hSrcInt hChF hCEq ep.child_notInput ep.child_notConst
        have hLPS := E.hInv.hLiveProps E.S.bs infoS (E.S.hbsMem.2 ▸ E.S.hfbs) hLvS
        obtain ⟨pNode, offVals, sliceValsE, hpNode, hOffSan, hSlSan, hEdgeToRoot⟩ := (hLPS.hEdgeMap pE trE (by rw [E.S.hbsMem.2, hCEq]; exact hEdgePar)).unpack
        rw [hpNode, Option.some.injEq] at hPaF; subst paE
        have hSlEnv := mapM_optEvalPureInt_scope0 E.hInv.hAg0 ep.outputSlice_safe hSlSan
        have hSlEAllNone : ∀ d v, sliceValsE[d]? = some (some v) → (canonCoord E.dstFinalBuf.rank c).getD d 0 = v := fun d v hdv => by
          exfalso; obtain ⟨hL, hA⟩ := mapM_except_eq_ok_iff.mp hSlEnv; have hdLt := (List.getElem?_eq_some_iff.mp hdv).1
          have hIt := hA d _ (some v) (List.getElem?_eq_getElem (by omega)) hdv
          cases h0 : trE.outputSlice[d]'(by omega) with
          | none => simp [h0] at hIt | some e => have := List.all_eq_true.mp (ep.bwd_outputSlice_eq htf ▸ hSinpSlNone) (some e) (h0 ▸ List.getElem_mem (by omega)); simp at this
        have hMapBack := ep.coord_eq_bwd_right htf E.ctx.opEnv.exprFns E.env offVals sliceValsE
          (mapM_evalPureInt_scope0 E.hInv.hAg0 ep.offsets_safe hOffSan) hSlEnv (canonCoord E.dstFinalBuf.rank c) cSrc hSlEAllNone
          (by rw [dropSlicedCoords_of_all_none hSinpSlNone]; exact hSrcMapM)
        have hPNodeRk : pNode.expr.dims.length = E.S.bd.dims.length := by rw [(E.ctx.ha.nodeValid E.S.hbdMem.1 (by rw [E.S.hbdMem.2, hPEq]; exact hpNode)).expr_eq]
        have hCanBack : (List.range pNode.expr.dims.length).map (fun d => (canonCoord E.dstFinalBuf.rank c).getD d 0) = canonCoord E.S.bd.dims.length c :=
          List.ext_getElem (by simp [canonCoord, hPNodeRk]) fun d hd1 _ => by simpa [canonCoord] using canonCoord_getD (by rw [hDFMapEq.2.2, E.S.hDstRankEq]; simpa [hPNodeRk] using hd1) c
        rw [hCanBack] at hMapBack
        rcases E.hDstProps with ⟨j, ob0, hj, hob0, hRk, _, hContP, _⟩ | ⟨bD, infoD, hfbD, hIntD, hLvD, hCurEq⟩
        · obtain ⟨_, _, hMapFRS⟩ := hLPS.hFullToRoot cSrc (hFullEq ▸ hSFMapEq.2)
          rcases hEdgeToRoot with ⟨_, hLvP, _⟩ | ⟨_, hPEqR, hToREq⟩
          · exact absurd (hPEq ▸ hj) (live_not_extOut E.hInv hLvP)
          · rw [hFullEq, hMapFRS, hToREq cSrc, hMapBack, live_rootBuf_eq_extOut E.hInv hLPS (hPEq.trans hPEqR) hj hob0, (hContP c hDFMapEq.2.1).2.2]
            exact toAllocCoord_congr (E.ctx.extBuf_coordMapInRange ob0 (List.mem_append_right _ (List.mem_of_getElem? hob0))) fun d hd => canonCoord_getD (by rw [← E.S.hDstRankEq, hRk]; exact hd) c
        · have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD; have hLPD := E.hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
          refine hFinishInt hfbD hIntD hLvD hCurEq hLvS hFullEq (by rw [hLPD.hRootSym, hLPS.hRootSym, hbMD.2, E.S.hbsMem.2, hPEq, hCEq]; exact (E.ctx.hal.acyclic cE pE trE hMemE).2.symm) ?_
          rcases hEdgeToRoot with ⟨pInfo, hLvP, hEqP⟩ | ⟨hLvNone, _, _⟩
          · rw [← hPEq, ← hbMD.2, hLvD, Option.some.injEq] at hLvP; subst pInfo; rw [hEqP cSrc, hMapBack]
            have hMutD := hLPD.hMutable (E.S.hDstRootMut bD infoD hfbD hIntD hLvD).1 (E.S.hDstRootMut bD infoD hfbD hIntD hLvD).2
            exact (hMutD.toRoot_congr (canonCoord E.S.bd.dims.length c) c fun d hd => canonCoord_getD (by have := Option.some.inj (E.S.hfbd.symm.trans hfbD); subst bD; exact hd) c).symm
          · rw [← hPEq, ← hbMD.2, hLvD] at hLvNone; cases hLvNone
  · exact Or.inl hSameBk

/-- Heap framing, per-cell write postcondition, and untouched-cell preservation for `emitCopyEdge`. -/
private structure CopyFrameResult (E : CopyEdgeData) : Prop where
  hFrame : CopyCurFrame E.st E.curSt' E.dstBuf0
  hPost : ∀ {dstId a₀}, E.dstBuf0.backing = .alloc dstId → E.st.heap.get? dstId = some a₀ → E.dstFinalBuf.backing = .alloc dstId → CellPostAt E
  hUnch : ∀ c, E.dstBuf0.ContainsCoord c → ¬ (MathBuf.CoordInOptBox E.outCropBox c ∧ ∀ d v, E.sliceVals[d]? = some (some v) → c.getD d 0 = v) →
    E.curSt'.heap.readBuf E.dstBuf0 c = E.curSt.heap.readBuf E.dstBuf0 c

private theorem CopyEdgeData.frameResult (E : CopyEdgeData) (V : CopyViews E) : CopyFrameResult E := by
  obtain ⟨hSems', hTrace', hTok', hLen', hSO', hWriteDetail⟩ := execCopyStmt_aliased_sound E.S.hPureSrcX E.hExec
  have hSO_fromSt : Heap.SameOutside (E.dstBuf0.allocId?.toList) E.st.heap E.curSt'.heap :=
    Heap.sameOutside_trans E.hCurFrame.2.2.2.2.1 fun id a hNot hget => hSO' id a (fun hm => hNot <|
      V.hDFBkCases.elim (fun hEq => by simpa [BufferVal.allocId?, hEq] using hm) (fun hNone => by simp [BufferVal.allocId?, BufBacking.allocId?, hNone] at hm)) hget
  have hAllocDetail : ∀ {dstId a₀}, E.dstBuf0.backing = .alloc dstId → E.st.heap.get? dstId = some a₀ →
      ∃ aC a₁, E.curSt.heap.get? dstId = some aC ∧ E.curSt'.heap.get? dstId = some a₁ ∧
        aC.dims = a₀.dims ∧ a₁.dims = a₀.dims ∧ a₁.elemSize = a₀.elemSize ∧ a₁.storage = a₀.storage ∧ a₁.alive = a₀.alive ∧ a₁.alive = aC.alive ∧
        (∀ key, ¬ CellInWrittenRegion [E.dstBuf0] dstId a₀.dims key → a₁.cells key = a₀.cells key) ∧
        (E.dstFinalBuf.backing = .alloc dstId → (∀ key, ¬ CellInWrittenRegion [E.dstFinalBuf] dstId a₀.dims key → a₁.cells key = aC.cells key) ∧ CellPostAt E) ∧
        (E.dstFinalBuf.backing ≠ .alloc dstId → a₁ = aC) := fun {dstId a₀} hDstBk hGetSt => by
    obtain ⟨aC, hGetC, hDC, hEC, hSC, hAlC, hUntC⟩ := E.hCurFrame.2.2.2.2.2 dstId a₀ hDstBk hGetSt
    by_cases hDFBk : E.dstFinalBuf.backing = .alloc dstId
    · obtain ⟨_, _, hDFMap, hDFInj⟩ := V.hDFAlloc dstId hDFBk
      obtain ⟨a₁, hGet1, hD1, hE1, hS1, hAl1, hUnt1, hPost1⟩ :=
        hWriteDetail dstId aC hDFBk hGetC (hAlC.trans (E.S.hDstAlive dstId a₀ hDstBk hGetSt)) V.hDFNb V.hDFCM
          (hDC ▸ hDFInj a₀.dims (V.hDACInj a₀.dims (E.dstInj hDstBk hGetSt))) (E.srcAliasedOk V aC.dims hDstBk hDFBk) (E.S.hPadDisjId dstId hDstBk)
      refine ⟨aC, a₁, hGetC, hGet1, hDC, hD1.trans hDC, hE1.trans hEC, hS1.trans hSC, hAl1.trans hAlC, hAl1, ?_, fun _ => ⟨hDC ▸ hUnt1, hPost1⟩, fun h => absurd hDFBk h⟩
      intro key hNotW0; rw [hUnt1 key ?_, hUntC key hNotW0]
      rintro ⟨bW, hbW, _, _, cW, hcW, hFoldW⟩; simp only [List.mem_singleton] at hbW; subst bW
      obtain ⟨hMapW, hcDACW⟩ := hDFMap cW hcW; have hCont0W := ((V.hDACCont _).mp hcDACW).1
      have hNE0 : E.dstBuf0.isEmpty = false := by cases hE : E.dstBuf0.isEmpty <;> [rfl; exact absurd hCont0W ((isEmpty_iff_no_coord E.S.hDstNb).mp hE _)]
      exact hNotW0 ⟨E.dstBuf0, List.mem_cons_self, hDstBk, hNE0, _, hCont0W, by rw [← hDC, ← (V.hDACMap _ hcDACW).2, ← hMapW]; exact hFoldW⟩
    · have hDFNone := V.hDFBkCases.resolve_left fun hEq => hDFBk (hEq.trans hDstBk)
      exact ⟨aC, aC, hGetC, hSO' dstId aC (by simp [BufferVal.allocId?, BufBacking.allocId?, hDFNone]) hGetC, hDC, hDC, hEC, hSC, hAlC, rfl, hUntC, fun h => absurd h hDFBk, fun _ => rfl⟩
  refine ⟨⟨hSems'.trans E.hCurFrame.1, hTrace'.trans E.hCurFrame.2.1, hTok'.trans E.hCurFrame.2.2.1, hLen'.trans E.hCurFrame.2.2.2.1, hSO_fromSt,
    fun _ _ hBk hG => let ⟨_, a₁, _, h1, _, h2, h3, h4, h5, _, h6, _⟩ := hAllocDetail hBk hG; ⟨a₁, h1, h2, h3, h4, h5, h6⟩⟩,
    fun hBk hG hDFBk => let ⟨_, _, _, _, _, _, _, _, _, _, _, hOnA, _⟩ := hAllocDetail hBk hG; (hOnA hDFBk).2, fun c hc0 hNotHit => ?_⟩
  obtain ⟨dstId, a₀, hDstBk, hGetSt, _⟩ := E.S.hDstBkAlloc c hc0
  obtain ⟨aC, a₁, hGetC, hGet1, hDC, hD1, _, _, _, hAlEq, _, hOnAlloc, hOnNone⟩ := hAllocDetail hDstBk hGetSt
  unfold Heap.readBuf; rw [(containsCoord_iff E.dstBuf0 c).mpr hc0, hDstBk]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hGet1, hGetC, hAlEq]
  by_cases hDFBk : E.dstFinalBuf.backing = .alloc dstId
  · cases aC.alive with | false => rfl | true =>
    simp only [Alloc.read, hD1, hDC]; apply (hOnAlloc hDFBk).1
    rintro ⟨bW, hbW, _, _, cW, hcW, hFoldW⟩; simp only [List.mem_singleton] at hbW; subst bW
    obtain ⟨_, _, hDFMap, _⟩ := V.hDFAlloc dstId hDFBk; obtain ⟨hMapW, hcDACW⟩ := hDFMap cW hcW
    set cFullW := if E.sinp.outputSlice.any Option.isSome then insertSlicedCoords E.sliceVals cW else cW
    rw [hMapW, (V.hDACMap cFullW hcDACW).2] at hFoldW
    have hEqC := E.dstInj hDstBk hGetSt cFullW c ((V.hDACCont cFullW).mp hcDACW).1 hc0 hFoldW
    refine hNotHit ⟨fun d lo? hi? hd => by rw [← hEqC d (by have := (List.getElem?_eq_some_iff.mp hd).1; have := V.hOCLen; omega)]; exact ((V.hDACCont cFullW).mp hcDACW).2 d lo? hi? hd,
      fun d v hdv => by
        rw [← hEqC d (by have := (List.getElem?_eq_some_iff.mp hdv).1; have := V.hSVLenLe; have := V.hDACRk; omega)]
        by_cases hOS : E.sinp.outputSlice.any Option.isSome = true
        · simpa [cFullW, hOS] using insertSlicedCoords_getD_some E.sliceVals cW d v hdv
        · have hOSpec := E.hOSSpec; simp only [Bool.eq_false_iff.mpr hOS, Bool.false_eq_true, ↓reduceIte] at hOSpec
          rw [hOSpec.2.2, List.getElem?_replicate] at hdv; split at hdv <;> simp at hdv⟩
  · rw [hOnNone hDFBk]

private theorem CopyEdgeData.inCropRel (E : CopyEdgeData) {c cSrc : Coord} {dstId : AllocId}
    (hcOC : MathBuf.CoordInOptBox E.outCropBox c) (hDstBk : E.dstBuf0.backing = .alloc dstId) (hEvSrc : SrcEvalAt E c cSrc) :
    ∃ inCropBox, evalPureBox E.ctx.opEnv.exprFns E.env E.sinp.inputCrop = .ok inCropBox ∧ InCropRel E inCropBox cSrc := by
  by_cases hHasIC : (!edgeInputCropImplied E.o E.dstBuf0.rank E.sinp.orig) = true
  · obtain ⟨ib, hEvIB, _, hContIB, hBkRdIB⟩ := E.srcCropProps hHasIC
    exact ⟨ib, hEvIB, by simp only [InCropRel, hHasIC, ↓reduceIte]; exact ⟨hContIB, fun x hx => ⟨(hBkRdIB x hx).1,
      ((hBkRdIB x hx).2 E.curSt.heap).trans (E.S.readSrcSame E.hPaddedCurEq hDstBk E.hCurFrame.2.2.2.2.1 E.hCurFrame.2.2.2.1 x)⟩⟩⟩
  · have hImp : edgeInputCropImplied E.o E.dstBuf0.rank E.sinp.orig = true := by cases hE : edgeInputCropImplied E.o E.dstBuf0.rank E.sinp.orig <;> simp_all
    have hIC := E.hICSpec; simp only [hHasIC, Bool.false_eq_true, ↓reduceIte] at hIC
    have hPts := (E.S.hSfP.copyProps E.copyOp E.isPadded E.hk).point_bounds E.sinp E.hsinp
    have hOrigP := (E.ctx.ha.resolved_valid.copy_struct E.sf.orig E.S.hSfP.orig_mem E.copyOp E.isPadded E.hk).2.1 E.sinp.orig E.S.hSinpMemOrig
    have hEvSanBox := (pointBox_eval_iff_mapM fun iv hiv => let ⟨e, h1, h2, _⟩ := hPts iv hiv; ⟨e, h1, h2⟩).mpr hEvSrc
    rw [dropSlicedCoords_eq_of_shape c (fun idx => E.S.hInpP.orig_eq ▸ E.S.hInpP.outputSlice_isSome idx),
      evalPureBox_sanBounds_eq E.ctx.ha E.ctx.hSan E.hInv.hAg0 E.hsf E.hsinp (by simp [E.ho])] at hEvSanBox
    obtain ⟨inCropOrig, hEvICOrig, hcICOrig⟩ := edgeInputCropImplied_sound hImp E.S.hDimsNd
      (E.S.hInpP.orig_eq ▸ E.S.hInpP.orig_outputCrop_pure E.ctx.hSan) E.evOCRoot hcOC
      (pointBox_optMapM_of_mapM (fun iv hiv => let ⟨e, h1, _⟩ := hOrigP iv hiv; ⟨e, h1⟩) ((pointBox_eval_iff_mapM hOrigP).mp hEvSanBox))
    exact ⟨inCropOrig, by rw [evalPureBox_agreeOn_scope E.S.hInpP.inputCrop_safe E.hInv.hAg0, E.S.hInpP.eval_inputCrop E.ctx.hSan, ← E.S.hInpP.orig_eq]; exact hEvICOrig,
      by simp only [InCropRel, hHasIC, Bool.false_eq_true, ↓reduceIte]; exact ⟨hIC, hcICOrig⟩⟩

private theorem srcFinal_hit_of_src0 {E : CopyEdgeData} {inCropBox : List (Option Int × Option Int)} {cSrc : Coord}
    (hICRel : InCropRel E inCropBox cSrc) (hNN0 : E.S.srcBuf0.isNull = false) (hcS0 : E.S.srcBuf0.ContainsCoord cSrc)
    (hcIC : MathBuf.CoordInOptBox inCropBox cSrc) : (!E.srcFinalBuf.isNull && E.srcFinalBuf.containsCoord cSrc) = true := by
  unfold InCropRel at hICRel; by_cases hHasIC : (!edgeInputCropImplied E.o E.dstBuf0.rank E.sinp.orig) = true
  · simp only [hHasIC, ↓reduceIte] at hICRel; have hcSF := (hICRel.1 cSrc).mpr ⟨hcS0, hcIC⟩
    have hNNSF : E.srcFinalBuf.isNull = false := by simp only [BufferVal.isNull, (hICRel.2 cSrc hcSF).1]; exact hNN0
    simp [hNNSF, (containsCoord_iff E.srcFinalBuf cSrc).mpr hcSF]
  · simp only [hHasIC, Bool.false_eq_true, ↓reduceIte] at hICRel; rw [hICRel.1]; simp [hNN0, (containsCoord_iff E.S.srcBuf0 cSrc).mpr hcS0]

private theorem CopyEdgeData.srcInRawIn (E : CopyEdgeData) {c cSrc : Coord} {inCropBox : List (Option Int × Option Int)}
    (hc0 : E.dstBuf0.ContainsCoord c) (hEvSrc : SrcEvalAt E c cSrc)
    (hEvIC : evalPureBox E.ctx.opEnv.exprFns E.env E.sinp.inputCrop = .ok inCropBox) (hcIC : MathBuf.CoordInOptBox inCropBox cSrc) :
    ∃ ob0, E.ctx.ap.scopeBoundsAt 0 E.o.buffer = some ob0 ∧
      (∀ (d : Nat) compIv outIv, (computeInputBounds E.sf.toFunc E.sinp.toFuncInput [ob0])[d]? = some compIv →
        evalPureInterval E.ctx.opEnv.exprFns E.ctx.sanEnv compIv = .ok outIv → OptIntervalContains outIv (cSrc.getD d 0)) ∧
      (∀ (d0 : Nat) iv0 lo0 hi0, (computeInputBounds E.sf.toFunc E.sinp.toFuncInput [ob0])[d0]? = some iv0 →
        evalPureInterval E.ctx.opEnv.exprFns E.ctx.sanEnv iv0 = .ok (some lo0, some hi0) → hi0 < lo0 → False) := by
  obtain ⟨ob0, hOb0, _, _, _⟩ := E.ctx.ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) E.S.bd E.S.hbdMem.1
  have hIn := copyEdge_src_in_rawIn E.ctx.hf E.hInv.hAg0 E.hsf E.hk E.ho E.hInv.hr E.hInv.foldIntEnv
    E.hInv.hAncLV E.hObR (E.S.hbdMem.2 ▸ hOb0) E.hEvObR ((E.hDstDom c).mp hc0) E.hsinp (by rw [← mapM_map_except]; exact hEvSrc) hEvIC hcIC
  exact ⟨ob0, E.S.hbdMem.2 ▸ hOb0, hIn, fun d0 iv0 lo0 hi0 hg he hlt => by obtain ⟨h1, h2⟩ := hIn d0 iv0 (some lo0, some hi0) hg he; have := h1 lo0 rfl; have := h2 hi0 rfl; omega⟩

private theorem CopyEdgeData.srcInternalAnc (E : CopyEdgeData) (hIntS : IsInternalBuf E.ctx.spec E.S.bs)
    {c cSrc : Coord} {inCropBox : List (Option Int × Option Int)} (hc0 : E.dstBuf0.ContainsCoord c) (hEvSrc : SrcEvalAt E c cSrc)
    (hEvIC : evalPureBox E.ctx.opEnv.exprFns E.env E.sinp.inputCrop = .ok inCropBox) (hcIC : MathBuf.CoordInOptBox inCropBox cSrc) :
    ∃ prod, E.ctx.spec.findProducer? E.S.bs.sym = some prod ∧ AncRawBounds E.ctx E.r E.env E.S.bs.sym prod cSrc := by
  have hProdSome := hIntS.hasProducer; cases hProd : E.ctx.spec.findProducer? E.S.bs.sym with
  | none => simp [hProd] at hProdSome
  | some prod =>
    have hPts := (E.S.hSfP.copyProps E.copyOp E.isPadded E.hk).point_bounds E.sinp E.hsinp
    exact ⟨prod, rfl, input_in_scopeBounds_of_anc E.ctx.hf E.hsf E.hInv.hr (by rw [E.hComp]; exact LoopNest.Ancestor.refl E.r)
      E.hInv.foldIntEnv E.hInv.hAncLV (outBoxesR := [E.obR]) (by simp [E.ho, E.hObR, bind, Option.bind, pure]) (eOutBoxesR := [E.eobR]) rfl
      (fun k' _ _ h1 h2 => by cases k' with | zero => simp at h1 h2; subst h1; subst h2; exact E.hEvObR | succ _ => simp at h1)
      (j := 0) (by simp [E.ho]) rfl ((E.hDstDom c).mp hc0) E.hsinp E.S.hfbs hIntS.notInput hIntS.notConst hProd
      ((pointBox_eval_iff_mapM fun iv hiv => let ⟨e, h1, h2, _⟩ := hPts iv hiv; ⟨e, h1, h2⟩).mpr hEvSrc) hEvIC (pointBox_coordInOptBox cSrc) hcIC⟩

private theorem CopyEdgeData.srcInternalMutCovers (E : CopyEdgeData) (hIntS : IsInternalBuf E.ctx.spec E.S.bs)
    {infoS : LiveBufInfo} (hLvS : E.live E.S.bs.sym = some infoS) (hMut : IsMutRoot E.ctx infoS.rootSym)
    {prod : Func} {cSrc : Coord} (hProd : E.ctx.spec.findProducer? E.S.bs.sym = some prod) (hInAnc : AncRawBounds E.ctx E.r E.env E.S.bs.sym prod cSrc) :
    infoS.fullBuf.ContainsCoord cSrc ∧ infoS.fullBuf.isNull = false ∧
    ∀ srcMB, E.ctx.valMap E.sinp.orig.buffer = some srcMB → E.st.heap.readBuf infoS.fullBuf cSrc = srcMB.data cSrc := by
  have hv := E.ctx.ha.resolved_valid; have hLP := E.hInv.hLiveProps E.S.bs infoS (E.S.hbsMem.2 ▸ E.S.hfbs) hLvS
  obtain ⟨allocBox, eAllocBox, hAllocBox, hEvAlloc, hFullIff, _⟩ := (hLP.hMutable hMut.1 hMut.2).allocBox_ok
  obtain ⟨_, _, _, hStAncR⟩ := E.hInv.hLiveSound E.S.bs.sym infoS hLvS
  have hStAncP := LoopNest.Ancestor.trans (hv.storeAt_internal_valid E.S.bs hIntS.mem hIntS.notInput hIntS.notOutput hIntS.notConst prod hProd).2.1
    (hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.2
  have hcInFull := (hFullIff cSrc).mpr (hInAnc (E.ctx.ap.resolved.storeAt E.S.bs.sym) hStAncR hStAncP allocBox eAllocBox hAllocBox hEvAlloc)
  refine ⟨hcInFull, E.hInv.live_mut_fullBuf_nonNull hLP hMut.1 hMut.2 hcInFull, fun srcMB hSrcVM => ?_⟩
  obtain ⟨r_anc, inBoxAnc, eInAnc, hAncR, hAncP, hInBoxAnc, hEvInAnc, hDoneAnc⟩ :=
    E.hPre E.sinp.orig E.S.hSinpMemOrig E.S.bs prod E.S.hfbs hIntS hProd ⟨hLP.hRootSym ▸ hMut.1, hLP.hRootSym ▸ hMut.2⟩
  exact ((hLP.hValDone srcMB (E.S.hbsMem.2 ▸ hSrcVM)).done_cell cSrc hcInFull (hDoneAnc cSrc (hInAnc r_anc hAncR hAncP inBoxAnc eInAnc hInBoxAnc hEvInAnc))).1

private theorem CopyEdgeData.srcReadBridge (E : CopyEdgeData) {srcMB : MathBuf}
    (hSrcVM : E.ctx.valMap E.sinp.orig.buffer = some srcMB) {c cSrc : Coord} {inCropBox : List (Option Int × Option Int)}
    (hc0 : E.dstBuf0.ContainsCoord c) (hEvSrc : SrcEvalAt E c cSrc)
    (hEvIC : evalPureBox E.ctx.opEnv.exprFns E.env E.sinp.inputCrop = .ok inCropBox) (hcIC : MathBuf.CoordInOptBox inCropBox cSrc) :
    (E.S.srcBuf0.isNull = false → E.S.srcBuf0.ContainsCoord cSrc → srcMB.ContainsCoord cSrc ∧ E.st.heap.readBuf E.S.srcBuf0 cSrc = srcMB.data cSrc) ∧
    (E.S.srcBuf0.isNull = true → srcMB.data cSrc = none) ∧
    (¬ E.S.srcBuf0.ContainsCoord cSrc → ¬ srcMB.ContainsCoord cSrc ∨ srcMB.data cSrc = none) := by
  rcases E.S.hSrcCls with ⟨kIn, hkIn, hInK⟩ | ⟨cb, hcb, hConstEq⟩ | ⟨hIntS, infoS, hLvS, hFullEq⟩
  · have hVMIn := E.ctx.hValMap.1 kIn E.sinp.orig.buffer E.S.srcBuf0 hkIn hInK; rw [hSrcVM, Option.some.injEq] at hVMIn; subst srcMB
    exact ⟨fun _ hcS => ⟨hcS, congrArg (fun m => m.data cSrc) (E.ctx.inBuf_read_eq E.hInv.hFrame (List.mem_of_getElem? hInK))⟩,
      (fun hN => by unfold readMathBuf Heap.readBuf; simp only [BufferVal.isNull] at hN; cases hbk : E.S.srcBuf0.backing <;> simp_all [BufBacking.isNone]), Or.inl⟩
  · rw [hConstEq]; have hVMC := E.ctx.hValMap.2.1 E.S.bs cb E.S.hbsMem.1 hcb; rw [E.S.hbsMem.2, hSrcVM, Option.some.injEq] at hVMC; subst srcMB
    exact ⟨fun _ hcS => ⟨hcS, readBuf_ofConst_eq E.st.heap cb hcS⟩, (fun hN => by simp [BufferVal.isNull, BufferVal.ofConst, BufBacking.isNone] at hN), Or.inl⟩
  · rw [hFullEq]; have hLP := E.hInv.hLiveProps E.S.bs infoS (E.S.hbsMem.2 ▸ E.S.hfbs) hLvS
    obtain ⟨prod, hProd, hInAnc⟩ := E.srcInternalAnc hIntS hc0 hEvSrc hEvIC hcIC
    have hSrcMBCont : srcMB.ContainsCoord cSrc := by
      obtain ⟨mb0, hmb0, hDom0⟩ := E.ctx.hIntDom_at E.S.bs hIntS; rw [E.S.hbsMem.2, hSrcVM, Option.some.injEq] at hmb0; subst mb0
      exact hDom0.elim (fun h => h cSrc) fun ⟨_, _, hBox0, hEvBox0, hDomBox⟩ => hDomBox cSrc (scope0_inBox E.hInv hIntS hProd hInAnc hBox0 hEvBox0)
    rcases extRo_or_mut E.ctx infoS.rootSym with hExtRo | hMut
    · have hRd := read_internal_extRo E.hInv hIntS hLP (E.S.hbsMem.2 ▸ hSrcVM) hProd hExtRo hInAnc
      exact ⟨fun _ _ => ⟨hSrcMBCont, hRd⟩,
        (fun hNull => by rw [← hRd]; unfold Heap.readBuf; simp only [BufferVal.isNull] at hNull; cases hbk : infoS.fullBuf.backing <;> simp_all [BufBacking.isNone]),
        fun hNotC => Or.inr (by rw [← hRd]; unfold Heap.readBuf; cases hB : infoS.fullBuf.containsCoord cSrc <;> [simp; exact absurd ((containsCoord_iff _ cSrc).mp hB) hNotC])⟩
    · obtain ⟨hcFull, hNN, hRdEq⟩ := E.srcInternalMutCovers hIntS hLvS hMut hProd hInAnc
      exact ⟨fun _ _ => ⟨hSrcMBCont, hRdEq srcMB hSrcVM⟩, (fun hN => by rw [hNN] at hN; cases hN), fun hnc => absurd hcFull hnc⟩

private theorem CopyEdgeData.padReadEq (E : CopyEdgeData) {pv : Var} {padInp : SanitizedFuncInput}
    {pb : BufferVal} {bp : BufferExpr} {pm : MathBuf} {c : Coord} (hIsPad : E.isPadded = true)
    (hInpsEq : E.sf.inputs = [E.sinp, padInp]) (hOrigInps : E.sf.orig.inputs = [E.sinp.orig, padInp.orig])
    (hpv : pv = padInp.orig.buffer) (hfbp : E.ctx.spec.findBuffer? pv = some bp) (hPCls : CopyBufCls E.ctx E.live pv bp pb)
    (hPMVM : E.ctx.valMap pv = some pm) (hc0 : E.dstBuf0.ContainsCoord c) (hcPad : pb.ContainsCoord c) : E.st.heap.readBuf pb c = pm.data c := by
  subst hpv; have hbpMem := (findBuffer?_eq_some_iff E.ctx.ha.resolved_valid.buf_syms_nodup).mp hfbp
  rcases hPCls with ⟨kP, hkP, hPK⟩ | ⟨cb, hcb, rfl⟩ | ⟨hIntP, infoP, hLvP, rfl⟩
  · have hVMP := E.ctx.hValMap.1 kP padInp.orig.buffer pb hkP hPK; rw [hPMVM, Option.some.injEq] at hVMP; subst pm
    exact congrArg (fun m => m.data c) (E.ctx.inBuf_read_eq E.hInv.hFrame (List.mem_of_getElem? hPK))
  · have hVMC := E.ctx.hValMap.2.1 bp cb hbpMem.1 hcb; rw [hbpMem.2, hPMVM, Option.some.injEq] at hVMC; subst pm; exact readBuf_ofConst_eq E.st.heap cb hcPad
  · have hLPP := E.hInv.hLiveProps bp infoP (hbpMem.2 ▸ hfbp) hLvP; have hProdSome := hIntP.hasProducer
    cases hProdP : E.ctx.spec.findProducer? bp.sym with | none => simp [hProdP] at hProdSome | some prodP =>
    have hPadAnc := pad_in_scopeBounds_of_anc E.ctx.hf E.hsf (hIsPad ▸ E.hk) E.ho hInpsEq E.hInv.hr
      (by rw [E.hComp]; exact LoopNest.Ancestor.refl E.r) E.hInv.foldIntEnv E.hInv.hAncLV E.hObR E.hEvObR ((E.hDstDom c).mp hc0) hfbp hIntP.notInput hIntP.notConst hProdP
    rcases extRo_or_mut E.ctx infoP.rootSym with hExtRoP | hMutP
    · exact read_internal_extRo E.hInv hIntP hLPP (hbpMem.2 ▸ hPMVM) hProdP hExtRoP hPadAnc
    · obtain ⟨r_anc, padBoxAnc, ePadAnc, hAncR, hAncP, hPadBoxAnc, hEvPadAnc, hDoneAnc⟩ :=
        E.hPre padInp.orig (by rw [hOrigInps]; simp) bp prodP hfbp hIntP hProdP ⟨hLPP.hRootSym ▸ hMutP.1, hLPP.hRootSym ▸ hMutP.2⟩
      exact ((hLPP.hValDone pm (hbpMem.2 ▸ hPMVM)).done_cell c hcPad (hDoneAnc c (hPadAnc r_anc hAncR hAncP padBoxAnc ePadAnc hPadBoxAnc hEvPadAnc))).1

private theorem CopyEdgeData.srcInternalMutOfNotExtRo (E : CopyEdgeData) (hIntS : IsInternalBuf E.ctx.spec E.S.bs)
    {infoS : LiveBufInfo} (hLvS : E.live E.S.bs.sym = some infoS) (hFullEq : E.S.srcBuf0 = infoS.fullBuf)
    {c cSrc : Coord} {inCropBox : List (Option Int × Option Int)} (hc0 : E.dstBuf0.ContainsCoord c) (hEvSrc : SrcEvalAt E c cSrc)
    (hEvIC : evalPureBox E.ctx.opEnv.exprFns E.env E.sinp.inputCrop = .ok inCropBox) (hcIC : MathBuf.CoordInOptBox inCropBox cSrc)
    (hNotExt : isSrcOfUnsafeCopyForExtRoot E.ctx.spec E.S.bs.sym = false → False) :
    E.S.srcBuf0.isNull = false ∧ E.S.srcBuf0.ContainsCoord cSrc := by
  have hLP := E.hInv.hLiveProps E.S.bs infoS (E.S.hbsMem.2 ▸ E.S.hfbs) hLvS
  have hMutS := (extRo_or_mut E.ctx infoS.rootSym).resolve_left fun hExtRo => hNotExt (E.ctx.extRoot_not_unsafeCopy hIntS (hLP.hRootSym ▸ hExtRo))
  obtain ⟨prod, hProd, hInAnc⟩ := E.srcInternalAnc hIntS hc0 hEvSrc hEvIC hcIC
  obtain ⟨hcS0, hNN0, _⟩ := E.srcInternalMutCovers hIntS hLvS hMutS hProd hInAnc; exact hFullEq ▸ ⟨hNN0, hcS0⟩

private theorem CopyEdgeData.paddedSrcMissFalse (E : CopyEdgeData) {srcMB : MathBuf} {padInp : SanitizedFuncInput}
    {c cSrc : Coord} {inCropBox : List (Option Int × Option Int)} (hSrcVM : E.ctx.valMap E.sinp.orig.buffer = some srcMB)
    (hIsPad : E.isPadded = true) (hInpsEq : E.sf.inputs = [E.sinp, padInp]) (hOrigInps : E.sf.orig.inputs = [E.sinp.orig, padInp.orig])
    (hc0 : E.dstBuf0.ContainsCoord c) (hEvSrc : SrcEvalAt E c cSrc) (hEvIC : evalPureBox E.ctx.opEnv.exprFns E.env E.sinp.inputCrop = .ok inCropBox)
    (hICRel : InCropRel E inCropBox cSrc) (hInSF : ¬ (!E.srcFinalBuf.isNull && E.srcFinalBuf.containsCoord cSrc) = true) :
    (MathBuf.coordInOptBox inCropBox cSrc && srcMB.containsCoord cSrc) = false := by
  by_cases hcIC : MathBuf.CoordInOptBox inCropBox cSrc
  · have hNotSrc0 : E.S.srcBuf0.isNull = false → ¬ E.S.srcBuf0.ContainsCoord cSrc := fun hNN0 hcS0 => hInSF (srcFinal_hit_of_src0 hICRel hNN0 hcS0 hcIC)
    suffices hNotMB : ¬ srcMB.ContainsCoord cSrc by cases hB : srcMB.containsCoord cSrc <;> [simp; exact absurd ((mathBuf_containsCoord_iff _ cSrc).mp hB) hNotMB]
    rcases E.S.hSrcCls with ⟨kIn, hkIn, hInK⟩ | ⟨cb, hcb, hConstEq⟩ | ⟨hIntS, infoS, hLvS, hFullEq⟩
    · obtain ⟨ob0, hOb0, _, hRawNE⟩ := E.srcInRawIn hc0 hEvSrc hEvIC hcIC
      exact (E.ctx.hChecks.paddedCopy_srcExt E.sf E.hsf E.copyOp E.o ob0 E.sinp padInp (hIsPad ▸ E.hk) E.ho hInpsEq hOb0 kIn E.S.srcBuf0
        (E.ctx.ha.spec_eq.symm ▸ hkIn) hInK).elim (fun ⟨_, _, _, _, h1, h2, h3⟩ => False.elim (hRawNE _ _ _ _ h1 h2 h3))
        fun hNN0 => by have hVM := E.ctx.hValMap.1 kIn _ _ hkIn hInK; rw [hSrcVM, Option.some.injEq] at hVM; subst srcMB; exact hNotSrc0 hNN0
    · have hVMC := E.ctx.hValMap.2.1 E.S.bs cb E.S.hbsMem.1 hcb; rw [E.S.hbsMem.2, hSrcVM, Option.some.injEq] at hVMC; subst srcMB
      have hNotC := hNotSrc0 (by simp [hConstEq, BufferVal.isNull, BufferVal.ofConst, BufBacking.isNone]); rw [hConstEq] at hNotC; exact hNotC
    · obtain ⟨hNN0, hcS0⟩ := E.srcInternalMutOfNotExtRo hIntS hLvS hFullEq hc0 hEvSrc hEvIC hcIC fun hU =>
        (isSrcOfUnsafeCopyForExtRoot_false_imp hU).1 E.sf.orig E.S.hSfP.orig_mem E.copyOp E.sinp.orig [padInp.orig] (hIsPad ▸ E.hk) hOrigInps E.S.hbsMem.2.symm
      exact absurd hcS0 (hNotSrc0 hNN0)
  · cases hB : MathBuf.coordInOptBox inCropBox cSrc <;> [simp; exact absurd ((coordInOptBox_iff inCropBox cSrc).mp hB) hcIC]

private theorem CopyEdgeData.unpaddedExtOutHit (E : CopyEdgeData) {c cSrc : Coord}
    {inCropBox : List (Option Int × Option Int)} (hUnpad : E.isPadded = false) (hExtOut : E.o.buffer ∈ E.ctx.spec.outputs)
    (hc0 : E.dstBuf0.ContainsCoord c) (hcOC : MathBuf.CoordInOptBox E.outCropBox c) (hEvSrc : SrcEvalAt E c cSrc)
    (hSrcOptEq : (E.sinp.bounds.mapM fun iv => match iv.min with
      | some e => (evalPureInt E.ctx.opEnv.exprFns (bindOutputCoords E.env E.o.dims (dropSlicedCoords E.sinp.outputSlice c)) e).toOption | none => none) = some cSrc)
    (hEvIC : evalPureBox E.ctx.opEnv.exprFns E.env E.sinp.inputCrop = .ok inCropBox)
    (hICRel : InCropRel E inCropBox cSrc) (hImpSan : edgeInputCropImplied E.o E.dstBuf0.rank E.sinp.toFuncInput = true) :
    (!E.srcFinalBuf.isNull && E.srcFinalBuf.containsCoord cSrc) = true := by
  obtain ⟨inCropImp, hEvImp, hcIC⟩ := edgeInputCropImplied_sound hImpSan E.S.hDimsNd
    (fun iv hiv => ⟨fun e he => ((E.S.hInpP.outputCrop_safe iv hiv).1 e he).1, fun e he => ((E.S.hInpP.outputCrop_safe iv hiv).2 e he).1⟩) E.hEvOC hcOC hSrcOptEq
  dsimp only [SanitizedFuncInput.toFuncInput] at hEvImp; rw [hEvIC, Except.ok.injEq] at hEvImp; subst inCropImp
  obtain ⟨ob0, hOb0, hInRaw, hRawNE⟩ := E.srcInRawIn hc0 hEvSrc hEvIC hcIC
  have hRawLen : (computeInputBounds E.sf.toFunc E.sinp.toFuncInput [ob0]).length = E.S.bs.dims.length := by
    have hBL := (E.ctx.ha.resolved_valid.copy_srcBounds_len E.sf.orig E.S.hSfP.orig_mem E.copyOp false (hUnpad ▸ E.hk)).2 rfl E.sinp.orig E.S.hSinpMemOrig E.S.bs E.S.hfbs
    simp [computeInputBounds, SanitizedFuncInput.toFuncInput, E.S.hInpP.bounds_len, ← E.S.hInpP.orig_eq, hBL]
  have hCovOfRaw : ∀ (dims : List DimVal), dims.length = E.S.bs.dims.length →
      (∀ d iv, (computeInputBounds E.sf.toFunc E.sinp.toFuncInput [ob0])[d]? = some iv →
        (dims.getD d DimVal.broadcast).stride = 0 ∨ ∃ lo hi, evalPureInterval E.ctx.opEnv.exprFns E.ctx.sanEnv iv = .ok (some lo, some hi) ∧
          (dims.getD d DimVal.broadcast).min ≤ lo ∧ hi ≤ (dims.getD d DimVal.broadcast).max) →
      ∀ (d : Nat) (dv : DimVal), dims[d]? = some dv → dv.Contains (cSrc.getD d 0) := fun dims hLen hCov d dv hd => by
    have hdLt := (List.getElem?_eq_some_iff.mp hd).1; have : dv = dims.getD d DimVal.broadcast := by rw [List.getD_eq_getElem?_getD, hd]; rfl
    subst dv
    exact (hCov d _ (List.getElem?_eq_getElem (by omega : d < (computeInputBounds E.sf.toFunc E.sinp.toFuncInput [ob0]).length))).elim Or.inl
      fun ⟨lo, hi, hEvD, hLo, hHi⟩ => let ⟨h1, h2⟩ := hInRaw d _ (some lo, some hi) (List.getElem?_eq_getElem (by omega)) hEvD
        Or.inr ⟨Int.le_trans hLo (h1 lo rfl), Int.le_trans (h2 hi rfl) hHi⟩
  have hSrc0Covers : E.S.srcBuf0.isNull = false ∧ E.S.srcBuf0.ContainsCoord cSrc := by
    rcases E.S.hSrcCls with ⟨kIn, hkIn, hInK⟩ | ⟨cb, hcb, hConstEq⟩ | ⟨hIntS, infoS, hLvS, hFullEq⟩
    · exact (E.ctx.hChecks.extCopy_srcExt E.sf E.hsf E.copyOp E.o ob0 (hUnpad ▸ E.hk) E.ho
        (E.ctx.ha.spec_eq.symm ▸ hExtOut) hOb0 E.sinp E.hsinp kIn E.S.srcBuf0 (E.ctx.ha.spec_eq.symm ▸ hkIn) hInK).elim
        (fun ⟨_, _, _, _, h1, h2, h3⟩ => False.elim (hRawNE _ _ _ _ h1 h2 h3)) fun ⟨hNN0, hCovAll⟩ => ⟨hNN0, hCovOfRaw E.S.srcBuf0.dims E.S.hSrcRk hCovAll⟩
    · exact (E.ctx.hChecks.extCopy_srcConst E.sf E.hsf E.copyOp E.o ob0 (hUnpad ▸ E.hk) E.ho
        (E.ctx.ha.spec_eq.symm ▸ hExtOut) hOb0 E.sinp E.hsinp E.S.bs cb (E.ctx.ha.spec_eq.symm ▸ E.S.hfbs) hcb).elim
        (fun ⟨_, _, _, _, h1, h2, h3⟩ => False.elim (hRawNE _ _ _ _ h1 h2 h3)) fun hCovAll => by
          rw [hConstEq]; exact ⟨by simp [BufferVal.isNull, BufferVal.ofConst, BufBacking.isNone],
            hCovOfRaw cb.dims (E.ctx.ha.rootBounds_const E.S.bs E.S.hbsMem.1 cb hcb).1.symm hCovAll⟩
    · exact E.srcInternalMutOfNotExtRo hIntS hLvS hFullEq hc0 hEvSrc hEvIC hcIC fun hU =>
        ((isSrcOfUnsafeCopyForExtRoot_false_imp hU).2 E.sf.orig E.S.hSfP.orig_mem E.copyOp E.o (hUnpad ▸ E.hk) E.ho E.sinp.orig E.S.hSinpMemOrig E.S.hbsMem.2.symm).1 hExtOut
  exact srcFinal_hit_of_src0 hICRel hSrc0Covers.1 hSrc0Covers.2 hcIC

private theorem CopyEdgeData.hitPost (E : CopyEdgeData) (V : CopyViews E) (F : CopyFrameResult E)
    {srcMB : MathBuf} {padMB? : Option MathBuf} {c : Coord} (hSrcVM : E.ctx.valMap E.sinp.orig.buffer = some srcMB)
    (hPadVM : match E.padSym? with | none => padMB? = none | some pv => ∃ pm, E.ctx.valMap pv = some pm ∧ padMB? = some pm)
    (hc0 : E.dstBuf0.ContainsCoord c) (hHit : MathBuf.CoordInOptBox E.outCropBox c ∧ ∀ d v, E.sliceVals[d]? = some (some v) → c.getD d 0 = v) :
    EdgePost E srcMB padMB? c := by
  rcases hHit with ⟨hcOC, hcSl⟩; obtain ⟨dstId, a₀, hDstBk, hGetSt, _⟩ := E.S.hDstBkAlloc c hc0
  set cSub := if E.sinp.outputSlice.any Option.isSome then dropSlicedCoords E.sinp.outputSlice c else c
  obtain ⟨hDFBk, hcSub, hDFMapEq⟩ := V.dfHit hc0 hcOC hcSl hDstBk
  obtain ⟨cSrc, hEvSrcCanon, hCellPost⟩ := F.hPost hDstBk hGetSt hDFBk cSub hcSub
  have hBindEq : bindOutputCoords E.env E.o.dims (canonCoord E.dstFinalBuf.rank cSub) = bindOutputCoords E.env E.o.dims (dropSlicedCoords E.sinp.outputSlice c) := by
    apply bindOutputCoords_congr; intro d hd; rw [canonCoord_getD (Nat.lt_of_lt_of_le hd V.hODimsLeFinal)]
    by_cases hOS : E.sinp.outputSlice.any Option.isSome = true
    · simp [cSub, hOS]
    · have hF := Bool.eq_false_iff.mpr hOS; simp [cSub, hF, dropSlicedCoords_of_all_none (all_isNone_of_any_isSome_false hF)]
  rw [hBindEq] at hEvSrcCanon
  have hSrcOptEq := pointBox_optMapM_of_mapM (fun iv hiv => let ⟨e, hm, _⟩ := (E.S.hSfP.copyProps E.copyOp E.isPadded E.hk).point_bounds E.sinp E.hsinp iv hiv; ⟨e, hm⟩) hEvSrcCanon
  have hReadDstEq : ∀ h : Heap, h.readBuf E.dstFinalBuf cSub = h.readBuf E.dstBuf0 c := fun h => by
    unfold Heap.readBuf; rw [(containsCoord_iff E.dstFinalBuf cSub).mpr hcSub, (containsCoord_iff E.dstBuf0 c).mpr hc0, hDFBk, hDstBk, hDFMapEq]
  obtain ⟨inCropBox, hEvIC, hICRel⟩ := E.inCropRel hcOC hDstBk hEvSrcCanon
  have hEvUnfold : evalCopyInputAt E.ctx.opEnv.exprFns E.ctx.rootEnv E.o E.sinp.orig srcMB padMB? c =
      if MathBuf.coordInOptBox inCropBox cSrc && srcMB.containsCoord cSrc then srcMB.data cSrc
      else match (generalizing := false) padMB? with | some pm => pm.data c | none => none :=
    (evalCopyInputAt_san_eq E.ctx.ha E.ctx.hSan E.hInv.hAg0 E.hsf E.hk E.hsinp (by simp [E.ho]) ⟨E.sliceVals, E.hEvOS⟩ srcMB padMB? c).symm.trans
      (evalCopyInputAt_eq_of_hit (inp := E.sinp.toFuncInput) ((V.sliceOkIff c).mpr hcSl) E.hEvOC ((coordInOptBox_iff E.outCropBox c).mpr hcOC) hSrcOptEq hEvIC)
  unfold CopyCellPost at hCellPost; rw [hReadDstEq E.curSt'.heap, hReadDstEq E.curSt.heap] at hCellPost
  by_cases hInSF : (!E.srcFinalBuf.isNull && E.srcFinalBuf.containsCoord cSrc) = true
  · simp only [hInSF, ↓reduceIte] at hCellPost; obtain ⟨v, hRdSF, hWrC⟩ := hCellPost
    simp_bool at hInSF; have hcSF := (containsCoord_iff E.srcFinalBuf cSrc).mp hInSF.2
    have ⟨hcIC, hNN0, hcS0, hRdS0⟩ : MathBuf.CoordInOptBox inCropBox cSrc ∧ E.S.srcBuf0.isNull = false ∧ E.S.srcBuf0.ContainsCoord cSrc ∧ E.st.heap.readBuf E.S.srcBuf0 cSrc = some v := by
      unfold InCropRel at hICRel; by_cases hHasIC : (!edgeInputCropImplied E.o E.dstBuf0.rank E.sinp.orig) = true
      · simp only [hHasIC, ↓reduceIte] at hICRel; obtain ⟨hcS0, hcIC⟩ := (hICRel.1 cSrc).mp hcSF; obtain ⟨hBkSF, hRdEqSF⟩ := hICRel.2 cSrc hcSF
        exact ⟨hcIC, by have := hInSF.1; simp only [BufferVal.isNull] at this ⊢; rwa [hBkSF] at this, hcS0, hRdEqSF.symm.trans hRdSF⟩
      · simp only [hHasIC, Bool.false_eq_true, ↓reduceIte] at hICRel; rcases hICRel with ⟨hEq, hcIC⟩
        exact ⟨hcIC, hEq ▸ hInSF.1, hEq ▸ hcSF, (E.S.readSrcSame E.hPaddedCurEq hDstBk E.hCurFrame.2.2.2.2.1 E.hCurFrame.2.2.2.1 cSrc).symm.trans (hEq ▸ hRdSF)⟩
    obtain ⟨hcMB, hRdMB⟩ := (E.srcReadBridge hSrcVM hc0 hEvSrcCanon hEvIC hcIC).1 hNN0 hcS0
    have hEvVal : evalCopyInputAt E.ctx.opEnv.exprFns E.ctx.rootEnv E.o E.sinp.orig srcMB padMB? c = some v := by
      rw [hEvUnfold, (coordInOptBox_iff inCropBox cSrc).mpr hcIC, (mathBuf_containsCoord_iff srcMB cSrc).mpr hcMB]; simpa using hRdMB.symm.trans hRdS0
    unfold EdgePost; cases hPad : E.padSym? <;> dsimp only <;> rw [hEvVal]
    · exact ⟨(fun v' hv' => by cases hv'; exact hWrC), (fun h => by cases h), fun _ _ _ _ => rfl⟩
    · exact hWrC
  · simp only [hInSF, Bool.false_eq_true, ↓reduceIte] at hCellPost
    have hPS := E.hPadSpec; have hPI := E.S.hPadInfo; unfold EdgePost; cases hPad : E.padSym? with
    | some pv =>
      simp only [hPad] at hPS hPI hPadVM ⊢; obtain ⟨padInp, hInpsEq, hOrigInps, hPadSymEq, _, hOSF, _, hPLeD⟩ := E.paddedPlain hPS.1
      have hpv : pv = padInp.orig.buffer := Option.some.inj (hPad.symm.trans hPadSymEq); subst hpv
      obtain ⟨pb, _, hEqP, _, bp, hfbp, hPRk, hPCM, hPCls⟩ := hPI; obtain ⟨pm, hPMVM, rfl⟩ := hPadVM
      simp only [hEqP] at hCellPost; obtain ⟨hInP, _, hRdP, hWrC⟩ := hCellPost
      have hPRkLeDF : pb.rank ≤ E.dstFinalBuf.rank := by have hOS := E.hOSSpec; simp only [hOSF, Bool.false_eq_true, ↓reduceIte] at hOS; rw [hOS.1, V.hDACRk, hPRk]; exact hPLeD bp hfbp
      have hCanonAgP : ∀ d < pb.rank, (canonCoord E.dstFinalBuf.rank cSub).getD d 0 = c.getD d 0 := fun d hd => by rw [canonCoord_getD (Nat.lt_of_lt_of_le hd hPRkLeDF)]; simp [cSub, hOSF]
      have hRdPEqC : E.curSt.heap.readBuf pb (canonCoord E.dstFinalBuf.rank cSub) = E.st.heap.readBuf pb c :=
        (readBuf_congr E.curSt.heap hPCM hCanonAgP).trans <| readBuf_eq_of_sameOutside_len
          (by simpa [BufferVal.allocId?, BufBacking.allocId?, hDstBk] using E.hCurFrame.2.2.2.2.1) E.hCurFrame.2.2.2.1 (E.S.hPadDisjId dstId hDstBk pb hEqP) c
      have hcPad := (ContainsCoord_congr pb hCanonAgP).mp ((containsCoord_iff pb _).mp (Bool.and_eq_true _ _ |>.mp hInP).2)
      rw [hEvUnfold, E.paddedSrcMissFalse hSrcVM hPS.1 hInpsEq hOrigInps hc0 hEvSrcCanon hEvIC hICRel hInSF]; simp only [Bool.false_eq_true, ↓reduceIte]
      rw [hWrC, ← hRdP, hRdPEqC, E.padReadEq hPS.1 hInpsEq hOrigInps rfl hfbp hPCls hPMVM hc0 hcPad]
    | none =>
      simp only [hPad] at hPS hPI hPadVM ⊢; rcases hPadVM with rfl; rw [hPI] at hCellPost
      have hEvNone : evalCopyInputAt E.ctx.opEnv.exprFns E.ctx.rootEnv E.o E.sinp.orig srcMB none c = none := by
        rw [hEvUnfold]; split
        · rename_i hB; simp_bool at hB; have hcIC := (coordInOptBox_iff inCropBox cSrc).mp hB.1; have hBr := E.srcReadBridge hSrcVM hc0 hEvSrcCanon hEvIC hcIC
          by_cases hN0 : E.S.srcBuf0.isNull = true
          · exact hBr.2.1 hN0
          · exact (hBr.2.2 fun hcS0 => hInSF (srcFinal_hit_of_src0 hICRel (Bool.eq_false_iff.mpr hN0) hcS0 hcIC)).resolve_left (not_not.mpr ((mathBuf_containsCoord_iff srcMB cSrc).mp hB.2))
        · rfl
      rw [hEvNone]; exact ⟨(fun _ h => by cases h), fun _ => hCellPost,
        fun hExtOut _ _ hImpSan => absurd (E.unpaddedExtOutHit hPS hExtOut hc0 hcOC hEvSrcCanon hSrcOptEq hEvIC hICRel hImpSan) hInSF⟩

private theorem CopyEdgeData.missPost (E : CopyEdgeData) (V : CopyViews E) (F : CopyFrameResult E)
    {srcMB : MathBuf} {padMB? : Option MathBuf} {c : Coord} (hc0 : E.dstBuf0.ContainsCoord c)
    (hNotHit : ¬ (MathBuf.CoordInOptBox E.outCropBox c ∧ ∀ d v, E.sliceVals[d]? = some (some v) → c.getD d 0 = v)) : EdgePost E srcMB padMB? c := by
  have hUnch := F.hUnch c hc0 hNotHit
  have hEvNone : evalCopyInputAt E.ctx.opEnv.exprFns E.ctx.rootEnv E.o E.sinp.orig srcMB padMB? c = none := by
    rw [(evalCopyInputAt_san_eq E.ctx.ha E.ctx.hSan E.hInv.hAg0 E.hsf E.hk E.hsinp (by simp [E.ho]) ⟨E.sliceVals, E.hEvOS⟩ srcMB padMB? c).symm]
    by_cases hSl : SliceAllOk E.ctx.opEnv.exprFns E.env E.sinp.outputSlice c = true
    · exact evalCopyInputAt_none_of_outCrop_false (inp := E.sinp.toFuncInput) E.hEvOC
        (by cases hB : MathBuf.coordInOptBox E.outCropBox c <;> [rfl; exact absurd ⟨(coordInOptBox_iff _ c).mp hB, (V.sliceOkIff c).mp hSl⟩ hNotHit])
    · exact evalCopyInputAt_none_of_slice_false (inp := E.sinp.toFuncInput) (Bool.eq_false_iff.mpr hSl)
  have hPS := E.hPadSpec; unfold EdgePost; cases hPad : E.padSym? with
  | some _ =>
    simp only [hPad] at hPS ⊢; exfalso; apply hNotHit
    obtain ⟨_, _, _, _, hSinpSlNone, _, hSrcOC0, _⟩ := E.paddedPlain hPS.1
    refine ⟨?_, fun d v hdv => ?_⟩
    · obtain ⟨eU, hEvU, hAllU⟩ := evalPureBox_of_all_unconstrained (fnEnv := E.ctx.opEnv.exprFns) (env := E.ctx.rootEnv) hSrcOC0
      have := E.evOCRoot; rw [hEvU, Except.ok.injEq] at this; subst eU; exact hAllU c
    · have hdS : d < E.sinp.outputSlice.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; have := V.hSVLen; omega
      have hG := V.hSVGet d _ (some v) (List.getElem?_eq_getElem hdS) hdv; have := List.all_eq_true.mp hSinpSlNone _ (List.getElem_mem hdS)
      cases h1 : E.sinp.outputSlice[d] <;> simp_all
  | none =>
    simp only [hPad] at hPS ⊢; rw [hEvNone]
    exact ⟨(fun _ h => by cases h), fun _ => hUnch, fun _ hSlSan hOCSan _ => by
      rw [E.hEvOC] at hOCSan; exact absurd ⟨(coordInOptBox_iff E.outCropBox c).mp hOCSan, (V.sliceOkIff c).mp hSlSan⟩ hNotHit⟩

/-! ### Main Theorem -/

/-- Single copy-edge soundness (heap-framed on `[dstBuf0]`):
    relates `curSt` → `curSt'` when `curSt` agrees with `st` outside `dstBuf0`. -/
theorem emitCopyEdge_step_sound {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st curSt curSt' : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hNotElimO : ctx.al.isEliminatedProducer o.buffer = false)
    (hPre : PreFuncInputsDone ctx r env done sf.orig)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    (hNotElimEdge : isPadded = false → ∀ idx, sf.inputs[idx]? = some sinp →
      ctx.al.forest.isEliminatedEdge sf.orig.id idx = false)
    (hPaddedCurEq : isPadded = true → curSt = st)
    {padSym? : Option Var}
    (hPadSpec : match padSym? with
      | none => isPadded = false
      | some pv => isPadded = true ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧ pv = padInp.orig.buffer)
    {dstBuf0 : BufferVal} {obR : BoxExpr} {eobR : List (Option Int × Option Int)}
    (hLkDst : env.lookupBuf o.buffer = some dstBuf0)
    (hObR : ctx.fp.curBoundsAt r o.buffer = some obR)
    (hEvObR : evalPureBox ctx.opEnv.exprFns env obR = .ok eobR)
    (hDstDom : ∀ c : Coord, dstBuf0.ContainsCoord c ↔ MathBuf.CoordInOptBox eobR c)
    (hDstProps :
      (∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some o.buffer ∧ ctx.outBufs[j]? = some ob0 ∧
        dstBuf0.rank = ob0.rank ∧
        (dstBuf0.backing = ob0.backing ∨ dstBuf0.backing = .none) ∧
        (∀ c, dstBuf0.ContainsCoord c → dstBuf0.backing = ob0.backing ∧ ob0.ContainsCoord c ∧ dstBuf0.toAllocCoord c = ob0.toAllocCoord c) ∧
        NonBroadcast dstBuf0 ∧ CoordMapInRange dstBuf0 ∧
        (∀ id a, ob0.backing = .alloc id → ctx.st₀.heap.get? id = some a → InjectiveStorage dstBuf0 a.dims)) ∨
      (∃ b info, ctx.spec.findBuffer? o.buffer = some b ∧ IsInternalBuf ctx.spec b ∧
        live b.sym = some info ∧ dstBuf0 = info.curBuf))
    (hCurFrame :
      curSt.sems = st.sems ∧ curSt.trace = st.trace ∧ curSt.nextTraceToken = st.nextTraceToken ∧
      curSt.heap.allocs.length = st.heap.allocs.length ∧
      Heap.SameOutside (dstBuf0.allocId?.toList) st.heap curSt.heap ∧
      ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
        ∃ a_c, curSt.heap.get? dstId = some a_c ∧
          a_c.dims = a₀.dims ∧ a_c.elemSize = a₀.elemSize ∧ a_c.storage = a₀.storage ∧ a_c.alive = a₀.alive ∧
          ∀ key, ¬ CellInWrittenRegion [dstBuf0] dstId a₀.dims key → a_c.cells key = a₀.cells key)
    (hEval : EvalStmt ctx.rtEnv env curSt (emitCopyEdge ctx.al copyOp o sinp padSym?) (.ok curSt')) :
    curSt'.sems = st.sems ∧ curSt'.trace = st.trace ∧ curSt'.nextTraceToken = st.nextTraceToken ∧
    curSt'.heap.allocs.length = st.heap.allocs.length ∧
    Heap.SameOutside (dstBuf0.allocId?.toList) st.heap curSt'.heap ∧
    (∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
      ∃ a₁, curSt'.heap.get? dstId = some a₁ ∧
        a₁.dims = a₀.dims ∧ a₁.elemSize = a₀.elemSize ∧ a₁.storage = a₀.storage ∧ a₁.alive = a₀.alive ∧
        ∀ key, ¬ CellInWrittenRegion [dstBuf0] dstId a₀.dims key → a₁.cells key = a₀.cells key) ∧
    ∀ (srcMB : MathBuf) (padMB? : Option MathBuf),
      ctx.valMap sinp.orig.buffer = some srcMB →
      (match padSym? with
       | none => padMB? = none
       | some pv => ∃ pm, ctx.valMap pv = some pm ∧ padMB? = some pm) →
      ∀ c : Coord, dstBuf0.ContainsCoord c →
        let ev := evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sinp.orig srcMB padMB? c
        (match padSym? with
         | some _ => curSt'.heap.readBuf dstBuf0 c = ev
         | none =>
           (∀ v, ev = some v → curSt'.heap.readBuf dstBuf0 c = some v) ∧
           (ev = none → curSt'.heap.readBuf dstBuf0 c = curSt.heap.readBuf dstBuf0 c) ∧
           (o.buffer ∈ ctx.spec.outputs →
             ((sinp.outputSlice.zipIdx).all fun (sliceE?, d) =>
               match sliceE? with
               | none => true
               | some e => match evalPureInt ctx.opEnv.exprFns env e with | .ok v => c.getD d 0 == v | .error _ => false) = true →
             (match evalPureBox ctx.opEnv.exprFns env sinp.outputCrop with
              | .ok box => MathBuf.coordInOptBox box c
              | .error _ => false) = true →
             edgeInputCropImplied o dstBuf0.rank sinp.toFuncInput = true →
             ev.isSome = true)) := by
  obtain ⟨S⟩ := prepareCopyEdge hInv hLiveComp hsf hk ho hComp hNotElimO hsinp hNotElimEdge (padSym? := padSym?)
    (by cases padSym? <;> exact hPadSpec) hDstProps
  obtain ⟨_, outCropBox, sliceVals, srcFinalBuf, dstAfterCropBuf, dstFinalBuf, hICSpec0, hEvOC, hOCSpec, hEvOS, hOSSpec, hExec⟩ :=
    emitCopyEdge_inv hsf hk ho hsinp S.hLkSrc hLkDst (padBuf? := S.padBuf?) (by cases padSym? <;> exact S.hLkPadSimple) hEval
  have hICSpec : if (!edgeInputCropImplied o dstBuf0.rank sinp.orig) then
      ∃ ib, evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok ib ∧ srcFinalBuf = S.srcBuf0.cropBuffer ib else srcFinalBuf = S.srcBuf0 := by
    have hRk : ((ctx.ap.spec.findBuffer? o.buffer).map (·.dims.length)).getD 0 = dstBuf0.rank := by rw [ctx.ha.spec_eq, S.hfbd, S.hDstRankEq]; rfl
    rw [hRk] at hICSpec0; split
    · next h => simp only [h, ↓reduceIte] at hICSpec0; obtain ⟨ib, _, h1, h2⟩ := hICSpec0; exact ⟨ib, h1, h2⟩
    · next h => simp only [h] at hICSpec0; exact hICSpec0.2
  let E : CopyEdgeData :=
    { ctx, r, env, live, done, st, curSt, curSt', sf, copyOp, isPadded, o, sinp, padSym?, dstBuf0, obR, eobR,
      hInv, hsf, hk, ho, hComp, hNotElimO, hPre, hsinp, hPaddedCurEq, hPadSpec, hObR, hEvObR, hDstDom, hDstProps,
      hCurFrame, S, outCropBox, sliceVals, srcFinalBuf, dstAfterCropBuf, dstFinalBuf, hICSpec, hEvOC, hOCSpec, hEvOS, hOSSpec, hExec }
  have V := E.views; have F := E.frameResult V
  refine ⟨F.hFrame.1, F.hFrame.2.1, F.hFrame.2.2.1, F.hFrame.2.2.2.1, F.hFrame.2.2.2.2.1, F.hFrame.2.2.2.2.2, fun srcMB padMB? hSrcVM hPadVM c hc0 => ?_⟩
  have hP : EdgePost E srcMB padMB? c := by
    by_cases hHit : MathBuf.CoordInOptBox E.outCropBox c ∧ ∀ d v, E.sliceVals[d]? = some (some v) → c.getD d 0 = v
    · exact E.hitPost V F hSrcVM (by cases padSym? <;> exact hPadVM) hc0 hHit
    · exact E.missPost V F hc0 hHit
  cases padSym? <;> exact hP

end Slinky.Builder
