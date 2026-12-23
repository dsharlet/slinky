/-
Single copy-edge completeness (emitCopyEdge_step_complete).
-/

module

public import Slinky.Builder.Soundness.AfterWrite
public import Slinky.Builder.Soundness.CopyEdgeHelpers

@[expose] public section

namespace Slinky.Builder

section CopyEdgeCompleteSec

private theorem readBuf_isSome_notNull_contains {h : Heap} {b : BufferVal} {c : Coord}
    (hs : (h.readBuf b c).isSome = true) : (!b.isNull && b.containsCoord c) = true := by
  unfold Heap.readBuf at hs
  split at hs <;> [simp at hs; cases hbk : b.backing <;> simp_all [BufferVal.isNull, BufBacking.isNone]]

private theorem mapM_pointBounds_ok {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {bs : BoxExpr}, (∀ iv ∈ bs, ∃ e, iv.min = some e) →
      (∀ iv ∈ bs, ∀ e, iv.min = some e → ∃ v : Int, evalPureInt fnEnv ρ e = .ok v) →
      ∃ cs : Coord, (bs.map fun iv => iv.min.getD (.const 0)).mapM (evalPureInt fnEnv ρ) = .ok cs
  | [], _, _ => ⟨[], rfl⟩
  | iv :: _, hp, hev => by
    obtain ⟨e, hm⟩ := hp iv List.mem_cons_self; obtain ⟨v, hv⟩ := hev iv List.mem_cons_self e hm
    obtain ⟨cr, hcr⟩ := mapM_pointBounds_ok (fun x hx => hp x (List.mem_cons_of_mem _ hx)) (fun x hx => hev x (List.mem_cons_of_mem _ hx))
    exact ⟨v :: cr, by simp [hm, hv, hcr, bind, Except.bind, pure, Except.pure]⟩

variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred}
  {st curSt : RuntimeState} {sf : SanitizedFunc} {copyOp : Option CopyOpId} {isPadded : Bool}
  {o : FuncOutput} {sinp : SanitizedFuncInput} {padSym? : Option Var} {dstBuf0 : BufferVal}
  {obR : BoxExpr} {eobR : List (Option Int × Option Int)}

/-- Shared completeness context bundled once per copy edge for private helpers. -/
private structure CopyCompCtx (ctx : SimCtx) (r : LoopRef) (env : Env) (live : LiveMap) (done : DonePred)
    (st : RuntimeState) (sf : SanitizedFunc) (copyOp : Option CopyOpId) (isPadded : Bool)
    (o : FuncOutput) (sinp : SanitizedFuncInput) (padSym? : Option Var) (dstBuf0 : BufferVal)
    (obR : BoxExpr) (eobR : List (Option Int × Option Int)) where
  cctx : CompleteCtx ctx
  hInv : SimInv ctx r env live done st
  S : CopyEdgeSetup ctx r env live st sf copyOp isPadded o sinp padSym? dstBuf0
  hsf : sf ∈ ctx.ap.sanFuncs
  hk : sf.orig.kind = .copy copyOp isPadded
  ho : sf.orig.outputs = [o]
  hComp : ctx.ap.resolved.computeAt sf.orig.id = r
  hPre : PreFuncInputsDone ctx r env done sf.orig
  hsinp : sinp ∈ sf.inputs
  hObR : ctx.fp.curBoundsAt r o.buffer = some obR
  hEvObR : evalPureBox ctx.opEnv.exprFns env obR = .ok eobR
  hPadSpec : match (generalizing := false) padSym? with
    | none => isPadded = false
    | some pv => isPadded = true ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧ pv = padInp.orig.buffer

private theorem orig_inputs_pair (hSfP : SanFuncProps ctx.spec ctx.ap sf) {padInp : SanitizedFuncInput}
    (hInpsEq : sf.inputs = [sinp, padInp]) : sf.orig.inputs = [sinp.orig, padInp.orig] := by
  have hL := hSfP.inputs_len; rw [hInpsEq] at hL
  rcases hO : sf.orig.inputs with _ | ⟨i0, _ | ⟨i1, _ | _⟩⟩ <;> try (simp [hO] at hL; done)
  simp [(hSfP.inputProps 0 sinp i0 (by simp [hInpsEq]) (by simp [hO])).orig_eq,
    (hSfP.inputProps 1 padInp i1 (by simp [hInpsEq]) (by simp [hO])).orig_eq]

/-- Uniformly proves `(st.heap.readBuf bv coord).isSome = true` for either a copy source or pad buffer. -/
private theorem copyBuf_read_isSome
    (E : CopyCompCtx ctx r env live done st sf copyOp isPadded o sinp padSym? dstBuf0 obR eobR)
    {inp : FuncInput} (hInMem : inp ∈ sf.orig.inputs)
    {b : BufferExpr} {bv : BufferVal} (hfb : ctx.spec.findBuffer? inp.buffer = some b)
    (hCls : CopyBufCls ctx live inp.buffer b bv)
    {coord : Coord} (hcReq : Box.ContainsCoord (E.cctx.reqBox b.sym) coord)
    (hInAnc : IsInternalBuf ctx.spec b → ∀ prod, ctx.spec.findProducer? b.sym = some prod →
      ∀ r_anc, ctx.spec.loops.Ancestor r_anc r → ctx.spec.loops.Ancestor r_anc (ctx.ap.resolved.computeAt prod.id) →
      ∀ box eBox, ctx.fp.rawBoundsAt r_anc b.sym = some box →
      evalPureBox ctx.opEnv.exprFns env box = .ok eBox → MathBuf.CoordInOptBox eBox coord) :
    (st.heap.readBuf bv coord).isSome = true := by
  have hv := ctx.ha.resolved_valid; have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  obtain ⟨mb, hVM, hDef⟩ := E.cctx.hDef b hbMem.1; obtain ⟨hcMB, hSome⟩ := hDef coord hcReq
  rcases hCls with ⟨kIn, hkIn, hInK⟩ | ⟨cb, hcb, rfl⟩ | ⟨hInt, info, hLv, rfl⟩
  · have hV := ctx.hValMap.1 kIn inp.buffer bv hkIn hInK; rw [← hbMem.2, hVM, Option.some.injEq] at hV; subst mb
    have hRd : st.heap.readBuf bv coord = (readMathBuf ctx.st₀.heap bv).data coord :=
      congrArg (fun m => m.data coord) (ctx.inBuf_read_eq E.hInv.hFrame (List.mem_of_getElem? hInK))
    rw [hRd]; exact hSome
  · have hV := ctx.hValMap.2.1 b cb hbMem.1 hcb; rw [hVM, Option.some.injEq] at hV; subst mb
    rw [readBuf_ofConst_eq st.heap cb hcMB]; exact hSome
  · have hLP := E.hInv.hLiveProps b info (hbMem.2 ▸ hfb) hLv
    cases hProd : ctx.spec.findProducer? b.sym with
    | none => have := hInt.hasProducer; simp [hProd] at this
    | some prod =>
      have hProdF := hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1
      by_cases hExtRo : info.rootSym ∈ ctx.spec.inputs ∨
          ∃ rb, ctx.spec.findBuffer? info.rootSym = some rb ∧ rb.constant.isSome = true
      · obtain ⟨mbRoot, hmbRoot⟩ := ctx.valMap_some_of_used (hExtRo.elim Or.inl fun ⟨rb, hfrb, hC⟩ =>
          let hrbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb; Or.inr (Or.inr (Or.inl ⟨rb, hrbM.1, hrbM.2, hC⟩)))
        rcases hLP.readExtRo hInt hVM hmbRoot (ctx.extRoot_not_fwdPad (hLP.hRootSym ▸ hExtRo)) hExtRo with
          hAll | ⟨box0, eBox0, hBox0, hEvBox0, hOnBox0⟩
        · rw [hAll coord]; exact hSome
        · obtain ⟨box0', hBox0', _, hSafe0, _⟩ := ctx.ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) b hInt.mem
          rw [hBox0, Option.some.injEq] at hBox0'; subst box0'
          rw [hOnBox0 coord (hInAnc hInt prod hProd 0 (LoopNest.root_ancestor hv.tree_wf E.hInv.hr)
            (LoopNest.root_ancestor hv.tree_wf hProdF.2.1) box0 eBox0 hBox0 ((evalPureBox_agreeOn_scope hSafe0 E.hInv.hAg0).trans hEvBox0))]
          exact hSome
      · push Not at hExtRo
        have hNC : ∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true :=
          fun rb hfrb => by cases h0 : rb.constant <;> [rfl; exact absurd (by simp [h0]) (hExtRo.2 rb hfrb)]
        obtain ⟨r_anc, inBoxAnc, eInAnc, hAncR, hAncP, hInBoxAnc, hEvInAnc, hDoneAnc⟩ :=
          E.hPre inp hInMem b prod hfb hInt hProd ⟨hLP.hRootSym ▸ hExtRo.1, hLP.hRootSym ▸ hNC⟩
        obtain ⟨allocBox, eAllocBox, hAllocBox, hEvAlloc, hFullIff, _⟩ := (hLP.hMutable hExtRo.1 hNC).allocBox_ok
        obtain ⟨_, _, _, hStAncR⟩ := E.hInv.hLiveSound b.sym info hLv
        have hStAncP := LoopNest.Ancestor.trans (hv.storeAt_internal_valid b hInt.mem hInt.notInput hInt.notOutput hInt.notConst prod hProd).2.1 hProdF.2.2
        have hcFull := (hFullIff coord).mpr (hInAnc hInt prod hProd _ hStAncR hStAncP allocBox eAllocBox hAllocBox hEvAlloc)
        rw [((hLP.hValDone mb hVM).done_cell coord hcFull (hDoneAnc coord (hInAnc hInt prod hProd r_anc hAncR hAncP inBoxAnc eInAnc hInBoxAnc hEvInAnc))).1]
        exact hSome

/-- Properties of the cropped/sliced destination view `dstFinalBuf` when non-null. -/
private theorem dstFinal_props
    (S : CopyEdgeSetup ctx r env live st sf copyOp isPadded o sinp padSym? dstBuf0)
    {ocOrig : List (Option Int × Option Int)} {sliceVals : List (Option Int)}
    (hEvOC : evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok ocOrig)
    (hEvOS : evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} sinp.outputSlice = .ok (sliceVals, {})) :
    let dstAfterCropBuf := if sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) then dstBuf0.cropBuffer ocOrig else dstBuf0
    let dstFinalBuf := if sinp.outputSlice.any Option.isSome then dstAfterCropBuf.sliceBuffer sliceVals else dstAfterCropBuf
    dstFinalBuf.isNull = false →
    NonBroadcast dstFinalBuf ∧ dstFinalBuf.backing = dstBuf0.backing ∧
    sliceVals.length = sinp.outputSlice.length ∧
    (∀ d : Nat, (sinp.outputSlice[d]?.bind id).isSome = (sliceVals[d]?.bind id).isSome) ∧
    ∀ cF, dstFinalBuf.ContainsCoord cF →
      let cFull := if sinp.outputSlice.any Option.isSome then insertSlicedCoords sliceVals cF else cF
      dstBuf0.ContainsCoord cFull ∧ MathBuf.CoordInOptBox ocOrig cFull := by
  intro dstAfterCropBuf dstFinalBuf hDFNN
  have hOCLen : ocOrig.length ≤ dstBuf0.rank := by
    have := (evalPureBox_getElem?_ok hEvOC).1; have := (S.hInOutValid sinp.orig S.hSinpMemOrig).1
    have hL := S.hInpP.outputCrop_len; have := S.hDstRankEq; rw [← S.hInpP.orig_eq] at hL; omega
  have hDAC : dstAfterCropBuf.rank = dstBuf0.rank ∧ NonBroadcast dstAfterCropBuf ∧ CoordMapInRange dstAfterCropBuf ∧
      (dstAfterCropBuf.backing = dstBuf0.backing ∨ dstAfterCropBuf.backing = .none) ∧
      ∀ c, dstAfterCropBuf.ContainsCoord c → dstBuf0.ContainsCoord c ∧ MathBuf.CoordInOptBox ocOrig c := by
    cases hOC : sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) with
    | false =>
      obtain ⟨eU, hEvU, hAllU⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := env) (all_unconstrained_of_any_false hOC)
      rw [hEvU, Except.ok.injEq] at hEvOC; subst eU; dsimp only [dstAfterCropBuf]; rw [hOC]; simp only [Bool.false_eq_true, ↓reduceIte]
      exact ⟨trivial, S.hDstNb, S.hDstCM, Or.inl trivial, fun c hc => ⟨hc, hAllU c⟩⟩
    | true =>
      dsimp only [dstAfterCropBuf]; rw [hOC]; simp only [↓reduceIte]
      exact ⟨cropBuffer_rank .., cropBuffer_nonBroadcast S.hDstNb _, coordMapInRange_cropBuffer S.hDstCM _, cropBuffer_backing_cases ..,
        fun c hc => ((cropBuffer_containsCoord_and_backing hOCLen fun d _ _ hgd _ => by
          have hd : d < dstBuf0.dims.length := by have := (List.getElem?_eq_some_iff.mp hgd).1; unfold BufferVal.rank at hOCLen; omega
          simpa [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd] using S.hDstNb _ (List.getElem_mem hd)).1 c).mp hc⟩
  obtain ⟨hSVLen, hSVGet⟩ := (evalOptIntExprList_getElem_iff S.hInpP.outputSlice_safe.1).mp hEvOS
  have hSVShape : ∀ d : Nat, (sinp.outputSlice[d]?.bind id).isSome = (sliceVals[d]?.bind id).isSome := fun d => by
    by_cases hd : d < sinp.outputSlice.length
    · have hdV : d < sliceVals.length := by omega
      have hG := hSVGet d _ _ (List.getElem?_eq_getElem hd) (List.getElem?_eq_getElem hdV)
      rw [List.getElem?_eq_getElem hd, List.getElem?_eq_getElem hdV]; cases h1 : sinp.outputSlice[d] <;> cases h2 : sliceVals[d] <;> simp_all
    · simp [List.getElem?_eq_none (by omega : sinp.outputSlice.length ≤ d), List.getElem?_eq_none (by omega : sliceVals.length ≤ d)]
  have hSVLenLe : sliceVals.length ≤ dstAfterCropBuf.rank := by
    have := (S.hInOutValid sinp.orig S.hSinpMemOrig).2.1; have hL := S.hInpP.outputSlice_len
    have := S.hDstRankEq; have := hDAC.1; rw [← S.hInpP.orig_eq] at hL; omega
  have hDF : NonBroadcast dstFinalBuf ∧ dstFinalBuf.backing = dstAfterCropBuf.backing ∧
      ∀ cF, dstFinalBuf.ContainsCoord cF → dstAfterCropBuf.ContainsCoord (if sinp.outputSlice.any Option.isSome then insertSlicedCoords sliceVals cF else cF) := by
    cases hOS : sinp.outputSlice.any Option.isSome with
    | false => dsimp only [dstFinalBuf]; rw [hOS]; simp only [Bool.false_eq_true, ↓reduceIte]; exact ⟨hDAC.2.1, trivial, fun _ hc => hc⟩
    | true =>
      have hDFEq : dstFinalBuf = dstAfterCropBuf.sliceBuffer sliceVals := by simp [dstFinalBuf, hOS]
      rw [hDFEq] at hDFNN ⊢; simp only [↓reduceIte]
      obtain ⟨_, hSlNb, hSlBk, _, hSlCont⟩ := sliceBuffer_props hSVLenLe hDAC.2.2.1
      split at hSlBk
      · rename_i hAll
        refine ⟨hSlNb hDAC.2.1, hSlBk, fun cF hcF => (hSlCont cF).mp ⟨hcF, fun d v hdv => ?_⟩⟩
        obtain ⟨hdLt, hEq⟩ := List.getElem?_eq_some_iff.mp hdv
        exact (DimVal.contains_iff _ _).mp (List.all_eq_true.mp hAll (some v, d) (List.mem_iff_getElem.mpr ⟨d, by simp [hdLt], by simp [hEq]⟩))
      · simp [BufferVal.isNull, hSlBk, BufBacking.isNone] at hDFNN
  have hDACBk := hDAC.2.2.2.1.resolve_right fun hN => by
    have : dstFinalBuf.backing = .none := hDF.2.1.trans hN; simp [BufferVal.isNull, this, BufBacking.isNone] at hDFNN
  exact ⟨hDF.1, hDF.2.1.trans hDACBk, hSVLen, hSVShape, fun cF hcF => hDAC.2.2.2.2 _ (hDF.2.2 cF hcF)⟩

/-- Source-hit branch of `CopyCellPre`. -/
private theorem srcHit_complete
    (E : CopyCompCtx ctx r env live done st sf copyOp isPadded o sinp padSym? dstBuf0 obR eobR)
    (hReadSrcSame : ∀ x, curSt.heap.readBuf E.S.srcBuf0 x = st.heap.readBuf E.S.srcBuf0 x)
    {ob0 : BoxExpr} {icOrig ocOrig : List (Option Int × Option Int)}
    (hOb0 : ctx.ap.scopeBoundsAt 0 E.S.bd.sym = some ob0)
    (hEvIC : evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok icOrig)
    (hEvOC : evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok ocOrig)
    (hMonoEdge : ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
      (computeInputBounds sf.toFunc sinp.toFuncInput [ob0])[d]? = some siv →
      (E.cctx.reqBox sinp.orig.buffer)[d]? = some civ →
      ∃ oi, evalPureInterval ctx.opEnv.exprFns ctx.sanEnv siv = .ok oi ∧ OptIntervalSubset oi (some civ.min, some civ.max))
    {cFull cSrc : Coord} (hcOC : MathBuf.CoordInOptBox ocOrig cFull) (hcEobR : MathBuf.CoordInOptBox eobR cFull)
    (hSrcOrigEv : (sinp.orig.bounds.map fun iv => iv.min.getD (.const 0)).mapM
      (evalPureInt ctx.opEnv.exprFns (bindOutputCoords ctx.rootEnv o.dims (dropSlicedCoords sinp.orig.outputSlice cFull))) = .ok cSrc)
    (hSrcSanEv : (sinp.bounds.map fun iv => iv.min.getD (.const 0)).mapM
      (evalPureInt ctx.opEnv.exprFns (bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice cFull))) = .ok cSrc) :
    let dstRank := (ctx.ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
    let srcFinalBuf := if !edgeInputCropImplied o dstRank sinp.orig then E.S.srcBuf0.cropBuffer icOrig else E.S.srcBuf0
    (!srcFinalBuf.isNull && srcFinalBuf.containsCoord cSrc) = true → (curSt.heap.readBuf srcFinalBuf cSrc).isSome = true := by
  intro dstRank srcFinalBuf hInSF; have hv := ctx.ha.resolved_valid; let S := E.S
  have hcSF : srcFinalBuf.ContainsCoord cSrc := (containsCoord_iff srcFinalBuf cSrc).mp ((Bool.and_eq_true _ _).mp hInSF).2
  have hSrcHit : MathBuf.CoordInOptBox icOrig cSrc ∧ curSt.heap.readBuf srcFinalBuf cSrc = st.heap.readBuf S.srcBuf0 cSrc := by
    cases hIC : !edgeInputCropImplied o dstRank sinp.orig with
    | true =>
      simp only [srcFinalBuf, hIC, ↓reduceIte] at hcSF ⊢
      have hNotImp : edgeInputCropImplied o S.bd.dims.length sinp.orig = false := by
        rw [← (show dstRank = S.bd.dims.length by simp [dstRank, ctx.ha.spec_eq, S.hfbd])]; simpa using hIC
      have hPadSrcOpt : isPadded = true → ∃ padInp, sf.inputs = [sinp, padInp] := fun hP => by
        have hPS := E.hPadSpec; cases padSym? with | none => simp [hP] at hPS | some _ => obtain ⟨_, pI, hEq, _⟩ := hPS; exact ⟨pI, hEq⟩
      obtain ⟨_, _, hContIB, hRdIB⟩ := srcBuf_cropBuffer_props E.hInv E.hsf E.hk E.ho S.hfbd E.hsinp hPadSrcOpt hNotImp S.hfbs S.hSrcRk S.hSrcCls hEvIC
      exact ⟨((hContIB cSrc).mp hcSF).2, ((hRdIB cSrc hcSF).2 curSt.heap).trans (hReadSrcSame cSrc)⟩
    | false =>
      simp only [srcFinalBuf, hIC, Bool.false_eq_true, ↓reduceIte] at hcSF ⊢
      have hICRoot : evalPureBox ctx.opEnv.exprFns ctx.rootEnv sinp.orig.inputCrop = .ok icOrig := by
        rw [S.hInpP.orig_eq, ← S.hInpP.eval_inputCrop ctx.hSan, ← evalPureBox_agreeOn_scope S.hInpP.inputCrop_safe E.hInv.hAg0]; exact hEvIC
      have hOCRoot : evalPureBox ctx.opEnv.exprFns ctx.rootEnv sinp.orig.outputCrop = .ok ocOrig := by
        rw [S.hInpP.orig_eq, ← S.hInpP.eval_outputCrop ctx.hSan, ← evalPureBox_agreeOn_scope S.hInpP.outputCrop_safe E.hInv.hAg0]; exact hEvOC
      obtain ⟨icImp, hEvImp, hcImp⟩ := edgeInputCropImplied_sound (by simpa using hIC) S.hDimsNd
        (S.hInpP.orig_eq ▸ S.hInpP.orig_outputCrop_pure ctx.hSan) hOCRoot hcOC
        (pointBox_optMapM_of_mapM (fun iv hiv => let ⟨e, h1, _⟩ := (hv.copy_struct sf.orig S.hSfP.orig_mem copyOp isPadded E.hk).2.1 sinp.orig S.hSinpMemOrig iv hiv; ⟨e, h1⟩) hSrcOrigEv)
      rw [hICRoot, Except.ok.injEq] at hEvImp; subst icImp; exact ⟨hcImp, hReadSrcSame cSrc⟩
  have hInRaw := copyEdge_src_in_rawIn ctx.hf E.hInv.hAg0 E.hsf E.hk E.ho E.hInv.hr E.hInv.foldIntEnv E.hInv.hAncLV
    E.hObR (S.hbdMem.2 ▸ hOb0) E.hEvObR hcEobR E.hsinp (by rw [← mapM_map_except]; exact hSrcSanEv) hEvIC hSrcHit.1
  have hRawLen : (computeInputBounds sf.toFunc sinp.toFuncInput [ob0]).length = S.bs.dims.length := by
    have hBL : sinp.orig.bounds.length = S.bs.dims.length := by
      cases isPadded with
      | false => exact (hv.copy_srcBounds_len sf.orig S.hSfP.orig_mem copyOp false E.hk).2 rfl sinp.orig S.hSinpMemOrig S.bs S.hfbs
      | true => have hPS := E.hPadSpec; cases padSym? with
        | none => simp at hPS
        | some _ => obtain ⟨_, padInp, hInpsEq, _⟩ := hPS; exact (hv.copy_srcBounds_len sf.orig S.hSfP.orig_mem copyOp true E.hk).1 rfl sinp.orig padInp.orig S.bs (orig_inputs_pair S.hSfP hInpsEq) S.hfbs
    simp [computeInputBounds, SanitizedFuncInput.toFuncInput, S.hInpP.bounds_len, ← S.hInpP.orig_eq, hBL]
  have hcReqS : Box.ContainsCoord (E.cctx.reqBox S.bs.sym) cSrc := fun d civ hGetC => by
    have hdRaw : d < (computeInputBounds sf.toFunc sinp.toFuncInput [ob0]).length := by
      have := (List.getElem?_eq_some_iff.mp hGetC).1; have := E.cctx.hReq.ranks S.bs S.hbsMem.1; omega
    obtain ⟨oi, hEvOi, hSubOi⟩ := hMonoEdge d _ civ (List.getElem?_eq_getElem hdRaw) (S.hbsMem.2.symm ▸ hGetC)
    have hC := optIntervalSubset_contains hSubOi (hInRaw d _ oi (List.getElem?_eq_getElem hdRaw) hEvOi); exact ⟨hC.1 _ rfl, hC.2 _ rfl⟩
  rw [hSrcHit.2]
  have hReqCur := (pointBox_eval_iff_mapM (fnEnv := ctx.opEnv.exprFns) (ρ := bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice cFull))
    (fun iv hiv => let ⟨e, h1, h2, _⟩ := (S.hSfP.copyProps copyOp isPadded E.hk).point_bounds sinp E.hsinp iv hiv; ⟨e, h1, h2⟩)).mpr hSrcSanEv
  exact copyBuf_read_isSome E S.hSinpMemOrig S.hfbs S.hSrcCls hcReqS fun hIntS prod hProd =>
    input_in_scopeBounds_of_anc ctx.hf E.hsf E.hInv.hr (by rw [E.hComp]; exact LoopNest.Ancestor.refl r)
      E.hInv.foldIntEnv E.hInv.hAncLV (outBoxesR := [obR]) (by simp [E.ho, E.hObR, bind, Option.bind, pure])
      (eOutBoxesR := [eobR]) rfl (fun k' ob eob h1 h2 => by cases k' with | zero => simp at h1 h2; subst h1; subst h2; exact E.hEvObR | succ _ => simp at h1)
      (j := 0) (by simp [E.ho]) rfl hcEobR E.hsinp S.hfbs hIntS.notInput hIntS.notConst hProd hReqCur hEvIC (pointBox_coordInOptBox cSrc) hSrcHit.1

/-- Pad-fallback branch of `CopyCellPre`. -/
private theorem padFallback_complete
    (E : CopyCompCtx ctx r env live done st sf copyOp isPadded o sinp padSym? dstBuf0 obR eobR)
    (hPaddedCurEq : isPadded = true → curSt = st) {sliceVals : List (Option Int)} {cF : Coord}
    (hcEobR : MathBuf.CoordInOptBox eobR (if sinp.outputSlice.any Option.isSome then insertSlicedCoords sliceVals cF else cF))
    (hcReqO : Box.ContainsCoord (E.cctx.reqBox o.buffer) (if sinp.outputSlice.any Option.isSome then insertSlicedCoords sliceVals cF else cF)) :
    match E.S.padBuf? with
    | some padBuf => (!padBuf.isNull && padBuf.containsCoord cF) = true ∧ (curSt.heap.readBuf padBuf cF).isSome = true
    | none => True := by
  let S := E.S
  cases padSym? with
  | none => rw [S.hPadInfo]; trivial
  | some pv =>
    obtain ⟨pb, _, hEqP, _, bp, hfbp, _, _, hPCls⟩ := S.hPadInfo
    obtain ⟨hIsPad, padInp, hInpsEq, rfl⟩ := E.hPadSpec; rw [show E.S.padBuf? = some pb from hEqP]; dsimp only
    have hv := ctx.ha.resolved_valid; have hbpMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbp
    have hInpsO := orig_inputs_pair S.hSfP hInpsEq
    obtain ⟨srcI0, padI0, o0, pb0, db0, hInps0, ho0, hSrcSl0, _, _, _, _, hfp0, hfd0, hPLeD⟩ :=
      (hv.copy_struct sf.orig S.hSfP.orig_mem copyOp true (hIsPad ▸ E.hk)).2.2.1 rfl
    rw [E.ho] at ho0; rw [hInpsO] at hInps0; simp only [List.cons.injEq, and_true] at ho0 hInps0
    rcases ho0 with rfl; rcases hInps0 with ⟨rfl, rfl⟩; rw [hfbp] at hfp0; rw [S.hfbd] at hfd0; cases hfp0; cases hfd0
    have hOSF : sinp.outputSlice.any Option.isSome = false := by
      rw [List.any_eq_false]; rintro (_ | e) hx; · simp
      obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hx
      have hSh := S.hInpP.outputSlice_isSome d; rw [List.getElem?_eq_getElem hd, hgd, ← S.hInpP.orig_eq] at hSh
      rcases hOD : sinp.orig.outputSlice[d]? with _ | (_ | _) <;> [simp_all; simp_all; exact absurd (List.all_eq_true.mp hSrcSl0 _ (List.mem_of_getElem? hOD)) (by simp)]
    simp only [hOSF, Bool.false_eq_true, ↓reduceIte] at hcReqO hcEobR
    have hcReqP : Box.ContainsCoord (E.cctx.reqBox bp.sym) cF := fun d ivP hGetP => by
      have hdLtO : d < (E.cctx.reqBox o.buffer).length := by
        have := (List.getElem?_eq_some_iff.mp hGetP).1; have := E.cctx.hReq.ranks bp hbpMem.1
        have hR := E.cctx.hReq.ranks S.bd S.hbdMem.1; rw [S.hbdMem.2] at hR; omega
      have hSub := (E.cctx.hCopyPure sf.orig S.hSfP.orig_mem copyOp isPadded E.hk).2 hIsPad o (by simp [E.ho])
        padInp.orig (by simp [hInpsO]) d _ ivP (List.getElem?_eq_getElem hdLtO) (by rw [hbpMem.2] at hGetP; exact hGetP)
      obtain ⟨hLoO, hHiO⟩ := hcReqO d _ (List.getElem?_eq_getElem hdLtO)
      have hC := optIntervalSubset_contains hSub ⟨by intro _ h; cases h; exact hLoO, by intro _ h; cases h; exact hHiO⟩
      exact ⟨hC.1 _ rfl, hC.2 _ rfl⟩
    have hRdSome := copyBuf_read_isSome E (by simp [hInpsO]) hfbp hPCls hcReqP fun hIntP prodP hProdP =>
      pad_in_scopeBounds_of_anc ctx.hf E.hsf (hIsPad ▸ E.hk) E.ho hInpsEq E.hInv.hr
        (by rw [E.hComp]; exact LoopNest.Ancestor.refl r) E.hInv.foldIntEnv E.hInv.hAncLV E.hObR E.hEvObR
        hcEobR hfbp hIntP.notInput hIntP.notConst hProdP
    rw [hPaddedCurEq hIsPad]; exact ⟨readBuf_isSome_notNull_contains hRdSome, hRdSome⟩

end CopyEdgeCompleteSec

/-- Single copy-edge completeness (progress): given `CompleteCtx`, `PreFuncInputsDone`, and a
    heap `curSt` framed on `dstBuf0` relative to `st`, `emitCopyEdge` terminates with `.ok curSt'`
    under `EvalStmtValid`. -/
theorem emitCopyEdge_step_complete {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st curSt : RuntimeState}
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
    (hNotElimEdge : isPadded = false → ∀ i, sf.inputs[i]? = some sinp →
      ctx.al.forest.isEliminatedEdge sf.orig.id i = false)
    {padSym? : Option Var}
    (hPadSpec : match padSym? with
      | none => isPadded = false
      | some pv => isPadded = true ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧ pv = padInp.orig.buffer)
    (hPaddedCurEq : isPadded = true → curSt = st)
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
      curSt.heap.allocs.length = st.heap.allocs.length ∧
      Heap.SameOutside (dstBuf0.allocId?.toList) st.heap curSt.heap ∧
      ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
        ∃ a_c, curSt.heap.get? dstId = some a_c ∧ a_c.alive = a₀.alive) :
    ∃ curSt' : RuntimeState, EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env curSt (emitCopyEdge ctx.al copyOp o sinp padSym?) (.ok curSt') := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨S⟩ := prepareCopyEdge (padSym? := padSym?) hInv hLiveComp hsf hk ho hComp hNotElimO hsinp hNotElimEdge (by cases padSym? <;> exact hPadSpec) hDstProps
  let E : CopyCompCtx ctx r env live done st sf copyOp isPadded o sinp padSym? dstBuf0 obR eobR :=
    ⟨cctx, hInv, S, hsf, hk, ho, hComp, hPre, hsinp, hObR, hEvObR, hPadSpec⟩
  obtain ⟨⟨icOrig, hICOrig⟩, ⟨ocOrig, hOCOrig⟩, hSlOrigEv, hBndOrigEv⟩ := (cctx.hCopyPure sf.orig S.hSfP.orig_mem copyOp isPadded hk).1 sinp.orig S.hSinpMemOrig
  have hEvIC : evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok icOrig := by
    rw [evalPureBox_agreeOn_scope S.hInpP.inputCrop_safe hInv.hAg0, S.hInpP.eval_inputCrop ctx.hSan, ← S.hInpP.orig_eq]; exact hICOrig
  have hEvOC : evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok ocOrig := by
    rw [evalPureBox_agreeOn_scope S.hInpP.outputCrop_safe hInv.hAg0, S.hInpP.eval_outputCrop ctx.hSan, ← S.hInpP.orig_eq]; exact hOCOrig
  obtain ⟨sliceVals, hEvOSOrig⟩ := evalOptIntExprList_of_all_ok (S.hInpP.orig_eq ▸ S.hInpP.orig_outputSlice_pure ctx.hSan) hSlOrigEv
  have hEvOS : evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} sinp.outputSlice = .ok (sliceVals, {}) := by
    rw [evalOptIntExprList_agreeOn _ _ {} _ (fun v hv0 => hInv.hAg0 v (S.hInpP.outputSlice_safe.2.2 v hv0)), S.hInpP.eval_outputSlice ctx.hSan, ← S.hInpP.orig_eq]; exact hEvOSOrig
  set dstRank := (ctx.ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
  set srcFinalBuf := if !edgeInputCropImplied o dstRank sinp.orig then S.srcBuf0.cropBuffer icOrig else S.srcBuf0
  set dstAfterCropBuf := if sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) then dstBuf0.cropBuffer ocOrig else dstBuf0
  set dstFinalBuf := if sinp.outputSlice.any Option.isSome then dstAfterCropBuf.sliceBuffer sliceVals else dstAfterCropBuf
  suffices ∃ curSt', execCopyStmt ctx.opEnv.exprFns (fun _ => true) env curSt srcFinalBuf (sinp.bounds.map fun iv => iv.min.getD (.const 0)) dstFinalBuf o.dims S.padBuf? = .ok curSt' by
    obtain ⟨curSt', hExec⟩ := this; exact ⟨curSt', emitCopyEdge_mk hsf hk ho hsinp S.hLkSrc hLkDst (by cases padSym? <;> exact S.hLkPadSimple) hEvIC hEvOC hEvOS hExec⟩
  apply execCopyStmt_aliased_complete S.hPureSrcX
  by_cases hSkip : (dstFinalBuf.isEmpty || dstFinalBuf.isNull) = true
  · exact Or.inl hSkip
  · right; simp only [Bool.or_eq_true, not_or] at hSkip
    obtain ⟨hDFNb, hDFBkEq0, hSVLen, hSVShape, hDFto0⟩ := dstFinal_props S hEvOC hEvOS (Bool.eq_false_iff.mpr hSkip.2)
    have ⟨cF0, hcF0⟩ : ∃ cF, dstFinalBuf.ContainsCoord cF := by by_contra hNo; push Not at hNo; exact hSkip.1 ((isEmpty_iff_no_coord hDFNb).mpr hNo)
    obtain ⟨dstId, a₀, hDstBk, hGetSt, hAlSt⟩ := S.hDstBkAlloc _ (hDFto0 cF0 hcF0).1
    obtain ⟨aC, hGetC, hAlC⟩ := hCurFrame.2.2 dstId a₀ hDstBk hGetSt
    have hMonoAll := analyze_mono_reqBox hv cctx.hRun ctx.hSan (fun v hvOut => by
      obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut; have hjB : j < ctx.outBufs.length := by have := ctx.outBufs_len; omega
      exact ⟨ctx.outBufs[j], buildSpecEnv_lookupBuf_out hv ctx.outBufs_len ctx.hRootEnv j v _ (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)⟩) cctx.hReq
    have hMonoR := (slideAndFold_mono_reqBox ctx.ha ctx.hSan hMonoAll.1 cctx.hReq (fun s hs1 _ node hnd => by
      rw [loopNest_get?_eq hs1] at hnd; obtain ⟨⟨stp, hStp, _⟩, _⟩ := cctx.hLoopsPure node (List.mem_of_getElem? hnd); exact ⟨stp, hStp⟩) cctx.hSlide).1 r hInv.hr env hInv.hAg0 hInv.foldIntEnv
    obtain ⟨ob0, hOb0, _, _, _⟩ := ctx.ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) S.bd S.hbdMem.1
    have hMonoEdge := hMonoAll.2.2.1 sf hsf [ob0] (by simp [ho, S.hbdMem.2 ▸ hOb0, bind, Option.bind, pure]) sinp hsinp
    have hDimSubO := (hMonoR S.bd S.hbdMem.1 (by cases hcb : S.bd.constant with | none => rfl | some _ =>
      exact absurd S.hbdMem.2.symm ((hv.buffers_disjoint_args_lets S.bd S.hbdMem.1).2.2 (by simp [hcb]) sf.orig S.hSfP.orig_mem o (by simp [ho])))).2 obR (S.hbdMem.2 ▸ hObR)
    refine ⟨dstId, aC, hDFBkEq0.trans hDstBk, hGetC, hAlC.trans hAlSt, hDFNb, S.hPadDisjId dstId hDstBk, fun cF hcFAll => ?_⟩
    have hcF : dstFinalBuf.ContainsCoord cF := (containsCoord_iff_domain hDFNb cF).mpr ((Box.mem_allCoords_iff _ _).mp hcFAll).2
    let cFull := if sinp.outputSlice.any Option.isSome then insertSlicedCoords sliceVals cF else cF
    obtain ⟨hcDst0, hcOC⟩ := hDFto0 cF hcF; have hcEobR : MathBuf.CoordInOptBox eobR cFull := (hDstDom cFull).mp hcDst0
    have hcReqO : Box.ContainsCoord (cctx.reqBox o.buffer) cFull := by
      rw [← S.hbdMem.2]; obtain ⟨_, hMapE⟩ := evalPureBox_getElem?_ok hEvObR; intro d civ hGetC
      have hdLt : d < obR.length := by have := (List.getElem?_eq_some_iff.mp hGetC).1; have := hDimSubO.1; omega
      obtain ⟨oi, hGetO, hEvIv⟩ := hMapE d obR[d] (List.getElem?_eq_getElem hdLt)
      obtain ⟨oi', hEvIv', hSub⟩ := hDimSubO.2 d obR[d] civ (List.getElem?_eq_getElem hdLt) hGetC
      rw [hEvIv, Except.ok.injEq] at hEvIv'; subst oi'; have hC := optIntervalSubset_contains hSub (hcEobR d oi.1 oi.2 hGetO); exact ⟨hC.1 _ rfl, hC.2 _ rfl⟩
    have hBindCF : bindOutputCoords env o.dims cF = bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice cFull) :=
      bindOutputCoords_congr env o.dims fun d _ => by
        cases hOS : sinp.outputSlice.any Option.isSome <;> simp only [cFull, hOS, Bool.false_eq_true, ↓reduceIte]
        · rw [dropSlicedCoords_of_all_none (all_isNone_of_any_isSome_false hOS)]
        · exact (dropSlicedCoords_insertSlicedCoords sinp.outputSlice sliceVals cF hSVLen.symm hSVShape d).symm
    have hOrigPts := (hv.copy_struct sf.orig S.hSfP.orig_mem copyOp isPadded hk).2.1 sinp.orig S.hSinpMemOrig
    obtain ⟨cSrc, hSrcOrigEv⟩ := mapM_pointBounds_ok (fun iv hiv => let ⟨e, h1, _⟩ := hOrigPts iv hiv; ⟨e, h1⟩) (hBndOrigEv o (by simp [ho]) cFull hcReqO)
    have hSrcSanEv : (sinp.bounds.map fun iv => iv.min.getD (.const 0)).mapM
        (evalPureInt ctx.opEnv.exprFns (bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice cFull))) = .ok cSrc := by
      refine (pointBox_eval_iff_mapM (fun iv hiv => let ⟨e, h1, h2, _⟩ := (S.hSfP.copyProps copyOp isPadded hk).point_bounds sinp hsinp iv hiv; ⟨e, h1, h2⟩)).mp ?_
      rw [dropSlicedCoords_eq_of_shape cFull fun idx => S.hInpP.orig_eq ▸ S.hInpP.outputSlice_isSome idx, evalPureBox_sanBounds_eq ctx.ha ctx.hSan hInv.hAg0 hsf hsinp (by simp [ho])]
      exact (pointBox_eval_iff_mapM hOrigPts).mpr hSrcOrigEv
    refine ⟨cSrc, by rw [hBindCF]; exact hSrcSanEv, ?_⟩
    unfold CopyCellPre; by_cases hInSF : (!srcFinalBuf.isNull && srcFinalBuf.containsCoord cSrc) = true
    · simp only [hInSF, ↓reduceIte]
      exact srcHit_complete E (S.readSrcSame hPaddedCurEq hDstBk hCurFrame.2.1 hCurFrame.1) hOb0 hEvIC hEvOC hMonoEdge hcOC hcEobR hSrcOrigEv hSrcSanEv hInSF
    · simp only [hInSF, Bool.false_eq_true, ↓reduceIte]; exact padFallback_complete E hPaddedCurEq hcEobR hcReqO

end Slinky.Builder
