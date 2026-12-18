/-
Copy-edge buffer lookup, point-box, slice/crop helpers, and shared `CopyEdgeSetup`.
-/

module

public import Slinky.Builder.Soundness.RootExtCover
public import Slinky.Builder.Soundness.StmtSpec

@[expose] public section

namespace Slinky.Builder

/-! ### Section 4b: `emitCopyEdge`, `emitCopy`, and `emitFunc` Soundness & Completeness -/

/-- Every variable in `OkVarAtScope spec ap.resolved ap.sanitizer r` has `v.id < ap.nextVarId`. -/
theorem var_lt_nextVarId_of_okVar {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} {v : Var}
    (h : OkVarAtScope spec ap.resolved ap.sanitizer r v) : v.id < ap.nextVarId :=
  Nat.lt_of_lt_of_le h.1 ha.san_next_le

/-- Every buffer symbol `b.sym` has `b.sym.id < ap.nextVarId`. -/
theorem bufSym_lt_nextVarId {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {b : BufferExpr} (hb : b ∈ spec.buffers) :
    b.sym.id < ap.nextVarId := by
  have := (mem_buffers_sym_lt_nextVarId ha.resolved_valid hb).2; have := ha.san_wf.init_le; rw [ha.san_init] at this; have := ha.san_next_le; omega

/-- `inputSymForUse ap b.sym` always has `.id < ap.nextVarId`. -/
theorem inputSymForUse_lt_nextVarId {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {b : BufferExpr} (hb : b ∈ spec.buffers) :
    (inputSymForUse ap b.sym).id < ap.nextVarId := by
  unfold inputSymForUse; obtain ⟨n, hfn, _⟩ := ha.nodes_complete b hb; rw [hfn]; dsimp only
  cases n.needsUncropped <;> simp only [Bool.false_eq_true, ↓reduceIte]
  · exact bufSym_lt_nextVarId ha hb
  · cases hu : n.uncroppedSym with
    | none => exact bufSym_lt_nextVarId ha hb
    | some u => exact (ha.uncropped_disjoint_hoisted n (List.mem_of_find?_eq_some hfn) u hu).2.1

/-- Setting any fresh variable `w` (`bound ≤ w.id`) preserves lookups strictly below `bound`. -/
theorem env_set_fresh_eq {env : Env} {w : Var} {rv : RuntimeVal} {v : Var} {bound : Nat}
    (hw : bound ≤ w.id) (hv : v.id < bound) : (env.set w rv) v = env v :=
  Env.set_ne env rv (by var_omega)

private theorem okVar_lt_al {ctx : SimCtx} {r : LoopRef} {v : Var}
    (h : OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer r v) : v.id < ctx.al.nextVarId :=
  Nat.lt_of_lt_of_le (var_lt_nextVarId_of_okVar ctx.ha h) (Nat.le_trans ctx.hf.nextVarId_ge ctx.hal.nextVarId_ge)
private theorem sanInput_info {spec : PipelineSpec} {ap : AnalyzedPipeline} (ha : AnalyzedValid spec ap)
    {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs) {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs) :
    ∃ (k : Nat) (hkO : k < sf.orig.inputs.length), sf.inputs[k]? = some sinp ∧
      SanFuncInputProps spec ap sf sinp sf.orig.inputs[k] ∧ sinp.orig ∈ sf.orig.inputs := by
  have hSfP := ha.sanFuncs_props sf hsf; obtain ⟨k, hkI, hgkI⟩ := List.getElem_of_mem hsinp
  have hkO : k < sf.orig.inputs.length := by have := hSfP.inputs_len; omega
  have hGet : sf.inputs[k]? = some sinp := by rw [List.getElem?_eq_getElem hkI, hgkI]
  have hP := hSfP.inputProps k sinp sf.orig.inputs[k] hGet (List.getElem?_eq_getElem hkO)
  exact ⟨k, hkO, hGet, hP, hP.orig_eq ▸ List.getElem_mem hkO⟩
private theorem extRoot_edge_props (ctx : SimCtx) {sym p : Var} {tr : AliasTransform}
    (hP : ctx.al.forest.parentOf? sym = some (p, tr))
    (hExtRo : ctx.al.forest.findRoot sym ∈ ctx.spec.inputs ∨
      ∃ rb, ctx.spec.findBuffer? (ctx.al.forest.findRoot sym) = some rb ∧ rb.constant.isSome = true) :
    isSrcOfUnsafeCopyForExtRoot ctx.spec sym = false ∧ tr.isPadded = false := by
  have hv := ctx.ha.resolved_valid; have hMem := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hP
  have hSameR : ctx.al.forest.findRoot p = ctx.al.forest.findRoot sym := (ctx.hal.acyclic sym p tr hMem).2.symm
  obtain ⟨rb, hfrb, hKind⟩ : ∃ rb, ctx.spec.findBuffer? (ctx.al.forest.findRoot sym) = some rb ∧
      (ctx.al.forest.findRoot sym ∈ ctx.spec.inputs ∨ rb.constant.isSome = true) :=
    hExtRo.elim (fun hIn => let ⟨rb, h, _⟩ := hv.inputs_valid _ hIn; ⟨rb, h, Or.inl hIn⟩) (fun ⟨rb, h, hC⟩ => ⟨rb, h, Or.inr hC⟩)
  have hrbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb
  obtain ⟨rn, hRnF, hRnV⟩ := ctx.ha.nodes_complete rb hrbM.1; rw [hrbM.2, ← hSameR] at hRnF
  have hEP := (ctx.hal.edges_valid sym p tr hMem).extRootProps rn hRnF
    (hKind.elim (fun hIn => Or.inl (hRnV.isInput_eq.trans (decide_eq_true_eq.mpr (hrbM.2.symm ▸ hIn)))) (fun hC => Or.inr (hRnV.isConstant_eq.trans hC)))
  exact ⟨hEP.safeCopy, hEP.unpadded⟩
private theorem isPureExprList_pointBounds : ∀ {bs : BoxExpr},
    (∀ iv ∈ bs, ∃ e, iv.min = some e ∧ isPureExpr e = true) → isPureExprList (bs.map fun iv => iv.min.getD (.const 0)) = true
  | [], _ => rfl
  | iv :: _, hp => by obtain ⟨e, hm, hpe⟩ := hp iv List.mem_cons_self; simp [hm, isPureExprList, hpe, isPureExprList_pointBounds (fun x hx => hp x (List.mem_cons_of_mem _ hx))]
private theorem extOut_alloc_of_contains {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    {ob0 : BufferVal} (hMem : ob0 ∈ ctx.outBufs) {c : Coord} (hc : ob0.ContainsCoord c) :
    ∃ id0 a₀, ob0.backing = .alloc id0 ∧ st.heap.get? id0 = some a₀ ∧ a₀.alive = true := by
  have hNE : ob0.isEmpty = false := by cases hE : ob0.isEmpty with | false => rfl | true => exact absurd hc ((isEmpty_iff_no_coord (ctx.outBuf_nonBroadcast ob0 hMem)).mp hE _)
  obtain ⟨id0, hId0⟩ := ctx.outBuf_hasAlloc ob0 hMem hNE; have hLive := ctx.outBuf_isLive hInv.hFrame hMem hId0
  cases hG : st.heap.get? id0 with | none => simp [Heap.isLive, hG] at hLive | some a₀ => exact ⟨id0, a₀, hId0, hG, by simpa [Heap.isLive, hG] using hLive⟩

/-- Helper: looking up a single copy source/pad buffer via `inputSymForUse` in `SimInv`. -/
theorem SimInv.lookupCopyBuf {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    {inp : FuncInput} (hinp : inp ∈ sf.orig.inputs) :
    ∃ (b : BufferExpr) (bv : BufferVal),
      ctx.spec.findBuffer? inp.buffer = some b ∧
      env.lookupBuf (inputSymForUse ctx.ap inp.buffer) = some bv ∧
      bv.rank = b.dims.length ∧
      CoordMapInRange bv ∧
      (∀ id, bv.backing = .alloc id → st.heap.isLive id = true) ∧
      ((∃ k : Nat, ctx.spec.inputs[k]? = some inp.buffer ∧ ctx.inBufs[k]? = some bv) ∨
       (∃ cb : ConstBuffer, b.constant = some cb ∧ bv = BufferVal.ofConst cb) ∨
       (IsInternalBuf ctx.spec b ∧ ∃ info, live b.sym = some info ∧ bv = info.fullBuf)) := by
  have hv := ctx.ha.resolved_valid; have hfMem := (ctx.ha.sanFuncs_props sf hsf).orig_mem
  obtain ⟨b, hfb, _, _, _, _, hKind⟩ := hv.funcs_inputs_valid sf.orig hfMem inp hinp
  have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb; have hNotOut := hv.outputs_sinks sf.orig hfMem inp hinp
  by_cases hIn : inp.buffer ∈ ctx.spec.inputs
  · obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hIn; have hkB : k < ctx.inBufs.length := by have := ctx.inBufs_len; omega
    have hGetIn : ctx.spec.inputs[k]? = some inp.buffer := by rw [List.getElem?_eq_getElem hk, hgk]
    have hSym : inputSymForUse ctx.ap inp.buffer = inp.buffer := by rw [← hbMem.2]; exact inputSymForUse_eq_self_of_extOrConst ctx.ha hbMem.1 (Or.inl (hbMem.2 ▸ hIn))
    exact ⟨b, ctx.inBufs[k], hfb, hSym ▸ hInv.hExtIn k _ _ hGetIn (List.getElem?_eq_getElem hkB), ctx.hInRank k _ b _ hGetIn hfb (List.getElem?_eq_getElem hkB),
      ctx.extBuf_coordMapInRange _ (List.mem_append_left _ (List.getElem_mem hkB)), fun _ => ctx.inBuf_isLive hInv.hFrame (List.getElem_mem hkB), Or.inl ⟨k, hGetIn, List.getElem?_eq_getElem hkB⟩⟩
  · cases hcb : b.constant with
    | some cb =>
      have hSym : inputSymForUse ctx.ap inp.buffer = inp.buffer := by rw [← hbMem.2]; exact inputSymForUse_eq_self_of_extOrConst ctx.ha hbMem.1 (Or.inr (Or.inr (by simp [hcb])))
      exact ⟨b, BufferVal.ofConst cb, hfb, by rw [hSym, ← hbMem.2]; exact hInv.hConst b hbMem.1 cb hcb,
        (ctx.ha.rootBounds_const b hbMem.1 cb hcb).1.symm, coordMapInRange_ofConst cb, fun _ hbk => by simp [BufferVal.ofConst] at hbk, Or.inr (Or.inl ⟨cb, hcb, rfl⟩)⟩
    | none =>
      obtain ⟨g, hg, og, hog, hgb⟩ := (hKind.resolve_left hIn).resolve_left (by simp [hcb])
      have hProd : ctx.spec.findProducer? b.sym = some g := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hg, og, hog, hgb.trans hbMem.2.symm⟩
      have hInt : IsInternalBuf ctx.spec b := ⟨hbMem.1, hbMem.2 ▸ hIn, hbMem.2 ▸ hNotOut, by simp [hcb], by simp [hProd]⟩
      have hSome := hLiveComp b hInt (hComp ▸ (hv.storeAt_internal_valid b hbMem.1 (hbMem.2 ▸ hIn) (hbMem.2 ▸ hNotOut) (by simp [hcb]) g hProd).2.2 sf.orig hfMem ⟨inp, hinp, hbMem.2.symm⟩)
      cases hLv : live b.sym with | none => simp [hLv] at hSome | some info =>
        have hLP := hInv.hLiveProps b info (hbMem.2 ▸ hfb) hLv
        have hFullRk : info.fullBuf.rank = b.dims.length := by
          cases hLP.hRoot with
          | internal _ _ _ hIR => exact (hLP.hMutable (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hIR.findBuffer).2 ▸ hIR.isInternal.notInput) (fun _ h => by rw [hIR.findBuffer, Option.some.injEq] at h; exact h ▸ hIR.isInternal.notConst)).full_rank
          | extOut _ _ hOR => exact (hLP.hMutable (fun hIn' => (List.nodup_append.mp hv.ext_nodup).2.2 _ (List.mem_append_right _ hIn') _ (List.mem_of_getElem? hOR.output_at) rfl) (fun _ h => by obtain ⟨_, h', hCN, _⟩ := hv.outputs_valid _ (List.mem_of_getElem? hOR.output_at); rw [h', Option.some.injEq] at h; exact h ▸ hCN)).full_rank
          | extIn _ _ h | constBuf _ _ h => exact h.full_rank
        exact ⟨b, info.fullBuf, hfb, hbMem.2 ▸ hLP.hEnvFull, hFullRk, hLP.hFullCM,
          fun _ hbk => hInv.live_alloc_isLive (hbMem.2 ▸ hfb) hLv ((hLP.hFullBacking.resolve_right (fun hN => by rw [hN] at hbk; cases hbk)).symm.trans hbk),
          Or.inr (Or.inr ⟨hInt, info, hLv, rfl⟩)⟩

/-- Unpack `isSrcOfUnsafeCopyForExtRoot spec sym = false`. -/
theorem isSrcOfUnsafeCopyForExtRoot_false_imp {spec : PipelineSpec} {sym : Var}
    (h : isSrcOfUnsafeCopyForExtRoot spec sym = false) :
    (∀ f ∈ spec.funcs, ∀ copyOp srcInp rest, f.kind = .copy copyOp true → f.inputs = srcInp :: rest →
      srcInp.buffer ≠ sym) ∧
    (∀ f ∈ spec.funcs, ∀ copyOp o, f.kind = .copy copyOp false → f.outputs = [o] →
      ∀ inp ∈ f.inputs, inp.buffer = sym →
        o.buffer ∉ spec.outputs ∧
        edgeInputCropImplied o ((spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) inp = true) := by
  unfold isSrcOfUnsafeCopyForExtRoot at h; simp only [List.any_eq_false] at h
  refine ⟨fun f hf _ _ _ hk hIns hEq => by simpa [hk, hIns, hEq] using h f hf, fun f hf _ o hk hOuts inp hinp hEq => ?_⟩
  have hF := h f hf; simp only [hk, hOuts, List.any_eq_true, not_exists, not_and] at hF
  have hN := hF inp hinp; rw [hEq] at hN; simp only [beq_self_eq_true, Bool.true_and] at hN; simp_bool at hN; push Not at hN
  exact ⟨fun hm => hN.1 (by simp [hm]), Bool.eq_true_of_not_eq_false hN.2⟩

/-- Any internal buffer whose alias root is an external input or constant has `isSrcOfUnsafeCopyForExtRoot = false`. -/
theorem SimCtx.extRoot_not_unsafeCopy (ctx : SimCtx) {b : BufferExpr}
    (hInt : IsInternalBuf ctx.spec b)
    (hExtRo : ctx.al.forest.findRoot b.sym ∈ ctx.spec.inputs ∨
      ∃ rb, ctx.spec.findBuffer? (ctx.al.forest.findRoot b.sym) = some rb ∧ rb.constant.isSome = true) :
    isSrcOfUnsafeCopyForExtRoot ctx.spec b.sym = false := by
  cases hP : ctx.al.forest.parentOf? b.sym with
  | some _ => exact (extRoot_edge_props ctx hP hExtRo).1
  | none =>
    rw [findRoot_of_parentOf?_none hP] at hExtRo; obtain ⟨rb, hfrb, hC⟩ := hExtRo.resolve_left hInt.notInput
    have hfb := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mpr ⟨hInt.mem, rfl⟩
    rw [hfb, Option.some.injEq] at hfrb; subst rb; have := hInt.notConst; cases h0 : b.constant <;> simp_all

/-- Any buffer whose alias root is an external input or constant has no forward padded parent edge. -/
theorem SimCtx.extRoot_not_fwdPad (ctx : SimCtx) {sym : Var}
    (hExtRo : ctx.al.forest.findRoot sym ∈ ctx.spec.inputs ∨
      ∃ rb, ctx.spec.findBuffer? (ctx.al.forest.findRoot sym) = some rb ∧ rb.constant.isSome = true) :
    ∀ p tr, ctx.al.forest.parentOf? sym = some (p, tr) → ¬ (tr.isForward = true ∧ tr.isPadded = true) :=
  fun _ _ hP ⟨_, hPad⟩ => by have := (extRoot_edge_props ctx hP hExtRo).2; simp [hPad] at this

/-- Any live internal buffer with a mutable root is non-null whenever it contains a coordinate. -/
theorem SimInv.live_mut_fullBuf_nonNull {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    {b : BufferExpr} {info : LiveBufInfo} (hLP : LiveBufValid ctx r env live done st b info)
    (hNI : info.rootSym ∉ ctx.spec.inputs) (hNC : ∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true)
    {c : Coord} (hc : info.fullBuf.ContainsCoord c) : info.fullBuf.isNull = false := by
  obtain ⟨hBkF, hcRoot, _⟩ := hLP.hFullToRoot c hc
  cases hLP.hRoot with
  | internal _ _ _ hIR => simp [BufferVal.isNull, hBkF, hIR.rootBacking_eq, BufBacking.isNone]
  | extOut _ _ hOR => obtain ⟨_, _, hId0, _⟩ := extOut_alloc_of_contains hInv (List.mem_of_getElem? hOR.outBuf_at) (hOR.rootBuf_eq ▸ hcRoot); simp [BufferVal.isNull, hBkF, hOR.rootBacking_eq, hId0, BufBacking.isNone]
  | extIn _ _ hInR => exact absurd (List.mem_of_getElem? hInR.input_at) hNI
  | constBuf rb _ hCR => have := hNC rb hCR.findBuffer; simp [hCR.constant_eq] at this

/-- Every coordinate `cSrc` produced by copy edge `sinp` at `cFull ∈ eobR` lies inside `computeInputBounds ... [ob0]`. -/
theorem copyEdge_src_in_rawIn {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {fnEnv : PureExprEnv} {sanEnv curEnv : Env}
    (hAg0 : ∀ v, OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0 v → curEnv v = sanEnv v)
    {sf : SanitizedFunc} (hsf : sf ∈ fp.base.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    {r : LoopRef} (hr : r < spec.loops.size)
    (hFInt : FoldIntEnv fp r curEnv)
    (hAncLV : AncLoopEnvOk spec fp fnEnv r curEnv)
    {obR ob0 : BoxExpr} {eobR : List (Option Int × Option Int)}
    (hObR : fp.curBoundsAt r o.buffer = some obR)
    (hOb0 : fp.base.scopeBoundsAt 0 o.buffer = some ob0)
    (hEvR : evalPureBox fnEnv curEnv obR = .ok eobR)
    {cFull cSrc : Coord} (hcR : MathBuf.CoordInOptBox eobR cFull)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    (hSrcEv : (sinp.bounds.mapM fun iv =>
      evalPureInt fnEnv (bindOutputCoords curEnv o.dims (dropSlicedCoords sinp.outputSlice cFull))
        (iv.min.getD (.const 0))) = .ok cSrc)
    {inCropBox : List (Option Int × Option Int)}
    (hEvIC : evalPureBox fnEnv curEnv sinp.inputCrop = .ok inCropBox)
    (hcIC : MathBuf.CoordInOptBox inCropBox cSrc) :
    let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [ob0]
    ∀ (d : Nat) (compIv : IntervalExpr) (outIv : Option Int × Option Int),
      rawIn[d]? = some compIv → evalPureInterval fnEnv sanEnv compIv = .ok outIv →
      OptIntervalContains outIv (cSrc.getD d 0) := by
  have ha := hf.base_valid; have hv := ha.resolved_valid; have hSfP := ha.sanFuncs_props sf hsf
  obtain ⟨outBoxes0, eOutBoxes0, hOB0, hLen0, hLenE0, hEv0, hSub0⟩ :=
    evalOutBoxes_to_anc hf hsf hr (LoopNest.root_ancestor hv.tree_wf hr) hFInt hAncLV
      (outBoxesR := [obR]) (by simp [ho, hObR, bind, Option.bind, pure]) (eOutBoxesR := [eobR]) rfl
      (fun k ob eob h1 h2 => by cases k with | zero => simp_all | succ _ => simp at h1)
  rcases outBoxes0 with _ | ⟨ob0', _ | _⟩ <;> try (simp [ho] at hLen0; done)
  rcases eOutBoxes0 with _ | ⟨eob0, _ | _⟩ <;> try (simp at hLenE0; done)
  have : ob0' = ob0 := by have hC0 : fp.curBoundsAt 0 o.buffer = some ob0 := hOb0; simp [ho, hC0, bind, Option.bind, pure] at hOB0; exact hOB0.symm
  subst ob0'; obtain ⟨bo, hfbo, hDimsNd, _, _, hInOutValid⟩ := hv.funcs_outputs_valid sf.orig hSfP.orig_mem o (by simp [ho])
  have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
  obtain ⟨ob0S, hOb0S, hLenOb0S, hSafeOb0S, _⟩ := ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) bo hboMem.1
  have := Option.some.inj (hOb0S.symm.trans (hboMem.2 ▸ hOb0)); subst ob0S
  have hEv0San : evalPureBox fnEnv sanEnv ob0 = .ok eob0 ∧ ∀ oi ∈ eob0, ∃ lo hi, oi = (some lo, some hi) := by
    obtain ⟨h1, h2⟩ := hEv0 0 ob0 eob0 rfl rfl; exact ⟨by rw [← evalPureBox_agreeOn_scope hSafeOb0S hAg0]; exact h1, h2⟩
  obtain ⟨_, _, _, hInpP, hSinpMemOrig⟩ := sanInput_info ha hsf hsinp
  have hUnslEq : ∀ d', unslicedDim sinp.outputSlice d' = unslicedDim sinp.orig.outputSlice d' :=
    unslicedDim_eq_of_isSome_eq (hInpP.orig_eq ▸ hInpP.outputSlice_len) (fun idx => hInpP.orig_eq ▸ hInpP.outputSlice_isSome idx)
  obtain ⟨_, hMapIC⟩ := evalPureBox_getElem?_ok (by rw [← evalPureBox_agreeOn_scope hInpP.inputCrop_safe hAg0]; exact hEvIC)
  obtain ⟨hLenSrc, hMapSrc⟩ := list_mapM_except_ok_iff.mp hSrcEv; intro rawIn d compIv outIv hcomp hOut
  have hdB : d < sinp.bounds.length := by have := (List.getElem?_eq_some_iff.mp hcomp).1; simpa [rawIn, computeInputBounds, SanitizedFuncInput.toFuncInput] using this
  have hdSrc : d < cSrc.length := by omega
  obtain ⟨eD, hMinD, hMaxD, _⟩ := (hSfP.copyProps copyOp isPadded hk).point_bounds sinp hsinp sinp.bounds[d] (List.getElem_mem hdB)
  have hEvD := hMapSrc d sinp.bounds[d] cSrc[d] (List.getElem?_eq_getElem hdB) (List.getElem?_eq_getElem hdSrc); rw [hMinD, Option.getD_some] at hEvD
  have hEvDSan : evalPureInt fnEnv (bindOutputCoords sanEnv o.dims (dropSlicedCoords sinp.outputSlice cFull)) eD = .ok cSrc[d] := by
    rw [← evalPureInt_agreeOn fnEnv eD (fun w hw => bindOutputCoords_agreeOn_scope0 hAg0 o.dims _ w (((hInpP.bounds_safe _ (List.getElem_mem hdB)).1 eD hMinD).2.2 w hw))]; exact hEvD
  have hEvIvD : evalPureInterval fnEnv (bindOutputCoords sanEnv o.dims (dropSlicedCoords sinp.outputSlice cFull)) sinp.bounds[d] = .ok (some cSrc[d], some cSrc[d]) := by
    rw [evalPureInterval_iff]; exact ⟨by simp [hMinD, OptEndpointEval, hEvDSan], by simp [hMaxD, OptEndpointEval, hEvDSan]⟩
  exact computeInputBounds_dim_sound (f := sf.toFunc) (inp := sinp.toFuncInput) (outBoxes := [ob0]) (evalOutBoxes := [eob0]) (j := 0) (o := o) (eob := eob0)
    (by simp [SanitizedFunc.toFunc, ho]) rfl (fun ob hob => by simp at hob; subst hob; exact boxSafe_true_of_scope hSafeOb0S)
    (fun k ob eob h1 h2 => by cases k with | zero => simp at h1 h2; subst h1; subst h2; exact hEv0San | succ _ => simp at h1)
    (fun iv hiv => ⟨fun e he => let h := (hInpP.bounds_safe iv hiv).1 e he; ⟨h.1, h.2.1⟩, fun e he => let h := (hInpP.bounds_safe iv hiv).2 e he; ⟨h.1, h.2.1⟩⟩)
    (boxSafe_true_of_scope hInpP.inputCrop_safe) (by simp [SanitizedFunc.toFunc, ho]) rfl hDimsNd
    (fun o' ho' v hv' => by simp [SanitizedFunc.toFunc, ho] at ho'; exact ho' ▸ hv')
    (fun d' hd' => by rw [SanitizedFuncInput.toFuncInput, hUnslEq d', show eob0.length = bo.dims.length by have := (evalPureBox_getElem?_ok hEv0San.1).1; omega]; exact (hInOutValid sinp.orig hSinpMemOrig).2.2 d' hd')
    (hSub0 0 eobR eob0 rfl rfl cFull hcR) (List.getElem?_eq_getElem hdB) hcomp hEvIvD
    (fun ic hic _ => let ⟨oi, hGetO, hEvO⟩ := hMapIC d ic hic; ⟨oi, hEvO, hcIC d oi.1 oi.2 hGetO⟩)
    ⟨fun _ h => by simp at h; subst h; simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdSrc], fun _ h => by simp at h; subst h; simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdSrc]⟩ hOut

/-- Unpack an all-unconstrained `BoxExpr` into `evalPureBox = .ok ...` containing all coords. -/
theorem evalPureBox_of_all_unconstrained {fnEnv : PureExprEnv} {env : Env} {box : BoxExpr}
    (h : box.all isUnconstrainedInterval = true) :
    ∃ eBox : List (Option Int × Option Int),
      evalPureBox fnEnv env box = .ok eBox ∧
      ∀ c : Coord, MathBuf.CoordInOptBox eBox c := by
  refine ⟨List.replicate box.length (none, none), ?_, fun c d lo? hi? hd => by rw [List.getElem?_replicate] at hd; split at hd <;> simp at hd; rcases hd with ⟨rfl, rfl⟩; simp⟩
  rw [evalPureBox_eq_ok_iff]; refine ⟨by simp, fun i iv eiv hiv heiv => ?_⟩
  have hu := List.all_eq_true.mp h iv (List.mem_of_getElem? hiv); simp only [isUnconstrainedInterval, Bool.and_eq_true, Option.isNone_iff_eq_none] at hu
  rw [List.getElem?_replicate] at heiv; split at heiv <;> simp at heiv; subst eiv; simp [evalPureInterval, hu.1, hu.2, bind, Except.bind]

/-- Unpack `any (fun iv => iv.min.isSome || iv.max.isSome) = false` into `all isUnconstrainedInterval = true`. -/
theorem all_unconstrained_of_any_false {box : BoxExpr}
    (h : box.any (fun iv => iv.min.isSome || iv.max.isSome) = false) :
    box.all isUnconstrainedInterval = true := by
  simp only [List.all_eq_true, List.any_eq_false] at h ⊢; intro iv hiv; have := h iv hiv; cases h1 : iv.min <;> cases h2 : iv.max <;> simp_all [isUnconstrainedInterval]

/-- Unpack `any Option.isSome = false` into `all Option.isNone = true`. -/
theorem all_isNone_of_any_isSome_false {xs : List (Option Expr)}
    (h : xs.any Option.isSome = false) :
    xs.all Option.isNone = true := by
  simp only [List.all_eq_true, List.any_eq_false] at h ⊢; intro x hx; have := h x hx; cases x <;> simp_all

/-- `evalOptIntExprList` on an all-`none` slice list evaluates to `List.replicate n none`. -/
theorem evalOptIntExprList_of_all_none {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} :
    ∀ {xs : List (Option Expr)},
      xs.all Option.isNone = true →
      evalOptIntExprList fnEnv td env st xs = .ok (List.replicate xs.length none, st)
  | [], _ => by simp [evalOptIntExprList]
  | none :: _, h => by simp only [List.all_cons, Bool.and_eq_true] at h; simp [evalOptIntExprList, bind, Except.bind, evalOptIntExprList_of_all_none h.2, List.replicate_succ]
  | some _ :: _, h => by simp at h

/-- `sliceBuffer` rank formula `(b.sliceBuffer vals).rank = b.rank - (vals.filter Option.isSome).length`. -/
theorem sliceBuffer_rank {b : BufferVal} {vals : List (Option Int)} (hLen : vals.length ≤ b.rank) :
    (b.sliceBuffer vals).rank = b.rank - (vals.filter Option.isSome).length := by
  rcases List.eq_nil_or_concat vals with rfl | ⟨init, last, hEq⟩
  · simp [BufferVal.sliceBuffer]
  · rw [List.concat_eq_append] at hEq; subst hEq
    have hLL : init.length < b.dims.length := by unfold BufferVal.rank at hLen; simp at hLen; omega
    have hZR : ((init ++ [last]).zipIdx).reverse = (last, init.length) :: (init.zipIdx).reverse := by rw [List.zipIdx_append, List.reverse_append]; simp
    cases last with
    | none => rw [show b.sliceBuffer (init ++ [none]) = b.sliceBuffer init by simp [BufferVal.sliceBuffer, hZR], sliceBuffer_rank (by simp at hLen; omega)]; simp
    | some v =>
      have hR1 : (b.sliceDim init.length v).rank = b.rank - 1 := by unfold BufferVal.sliceDim BufferVal.rank; simp [hLL, List.length_eraseIdx_of_lt hLL]
      rw [show b.sliceBuffer (init ++ [some v]) = (b.sliceDim init.length v).sliceBuffer init by simp [BufferVal.sliceBuffer, hZR], sliceBuffer_rank (by rw [hR1]; simp at hLen; omega), hR1]; simp; omega
termination_by vals.length

/-- `(xs.filter Option.isSome).length = (ys.filter Option.isSome).length` when lengths and `isSome` masks match. -/
theorem filter_isSome_length_eq {α β : Type} :
    ∀ (xs : List (Option α)) (ys : List (Option β)),
      xs.length = ys.length →
      (∀ d : Nat, (xs[d]?.bind id).isSome = (ys[d]?.bind id).isSome) →
      (xs.filter Option.isSome).length = (ys.filter Option.isSome).length
  | [], [], _, _ => rfl
  | [], _ :: _, h, _ | _ :: _, [], h, _ => by simp at h
  | x :: xr, y :: yr, hlen, hsh => by
    have h0 := hsh 0; simp only [List.getElem?_cons_zero, Option.bind_some, id_eq] at h0
    have := filter_isSome_length_eq xr yr (by simpa using hlen) (fun d => by simpa using hsh (d + 1)); cases x <;> cases y <;> simp_all

/-- `execCopyStmt` agrees under two environments whose `evalIntExprList` agrees on `srcX`. -/
theorem execCopyStmt_agreeOn {fnEnv : PureExprEnv} {td : TaskId → Bool} {env₁ env₂ : Env}
    {st : RuntimeState} {src dst : BufferVal} {srcX : List Expr} {dstX : List Var}
    {pad? : Option BufferVal}
    (hAg : ∀ c s, evalIntExprList fnEnv td (bindOutputCoords env₁ dstX c) s srcX =
                  evalIntExprList fnEnv td (bindOutputCoords env₂ dstX c) s srcX) :
    execCopyStmt fnEnv td env₁ st src srcX dst dstX pad? =
    execCopyStmt fnEnv td env₂ st src srcX dst dstX pad? := by
  unfold execCopyStmt; split <;> [rfl; exact congrArg (fun f => List.foldlM f st _) (funext fun curSt => funext fun c => by simp only [bind, Except.bind, hAg c curSt])]

/-- Unfold `evalCopyInputAt` when slice, outputCrop, bounds, and inputCrop all evaluate cleanly. -/
theorem evalCopyInputAt_eq_of_hit {fnEnv : PureExprEnv} {ρ : Env} {o : FuncOutput}
    {inp : FuncInput} {srcBuf : MathBuf} {padBuf? : Option MathBuf} {c : Coord}
    (hSl : ((inp.outputSlice.zipIdx).all fun (sliceE?, d) =>
      match sliceE? with
      | none => true
      | some e => match evalPureInt fnEnv ρ e with | .ok v => c.getD d 0 == v | .error _ => false) = true)
    {outBox : List (Option Int × Option Int)}
    (hOC : evalPureBox fnEnv ρ inp.outputCrop = .ok outBox)
    (hInOC : MathBuf.coordInOptBox outBox c = true)
    {cSrc : Coord}
    (hSrc : inp.bounds.mapM (fun iv => match iv.min with
      | some e => (evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice c)) e).toOption
      | none => none) = some cSrc)
    {inBox : List (Option Int × Option Int)}
    (hIC : evalPureBox fnEnv ρ inp.inputCrop = .ok inBox) :
    evalCopyInputAt fnEnv ρ o inp srcBuf padBuf? c =
      if MathBuf.coordInOptBox inBox cSrc && srcBuf.containsCoord cSrc then srcBuf.data cSrc
      else match padBuf? with | some pm => pm.data c | none => none := by
  unfold evalCopyInputAt; dsimp only; split
  · next h => rw [Bool.not_eq_true'] at h; exact absurd (h.symm.trans hSl) (by decide)
  · rw [hOC]; dsimp only; split
    · next h => rw [Bool.not_eq_true'] at h; exact absurd (h.symm.trans hInOC) (by decide)
    · split
      · next hN => cases hN.symm.trans hSrc
      · next _ hS => cases Option.some.inj (hS.symm.trans hSrc); rw [hIC]; rfl

/-- `evalCopyInputAt` returns `none` when slice check is false. -/
theorem evalCopyInputAt_none_of_slice_false {fnEnv : PureExprEnv} {ρ : Env} {o : FuncOutput}
    {inp : FuncInput} {srcBuf : MathBuf} {padBuf? : Option MathBuf} {c : Coord}
    (hSl : ((inp.outputSlice.zipIdx).all fun (sliceE?, d) =>
      match sliceE? with
      | none => true
      | some e => match evalPureInt fnEnv ρ e with | .ok v => c.getD d 0 == v | .error _ => false) = false) :
    evalCopyInputAt fnEnv ρ o inp srcBuf padBuf? c = none := by
  unfold evalCopyInputAt; dsimp only; split <;> [rfl; exact absurd (Eq.trans (congrArg (! ·) hSl) rfl) ‹_›]

/-- `evalCopyInputAt` returns `none` when outputCrop check is false. -/
theorem evalCopyInputAt_none_of_outCrop_false {fnEnv : PureExprEnv} {ρ : Env} {o : FuncOutput}
    {inp : FuncInput} {srcBuf : MathBuf} {padBuf? : Option MathBuf} {c : Coord}
    {outBox : List (Option Int × Option Int)}
    (hOC : evalPureBox fnEnv ρ inp.outputCrop = .ok outBox)
    (hOutOC : MathBuf.coordInOptBox outBox c = false) :
    evalCopyInputAt fnEnv ρ o inp srcBuf padBuf? c = none := by
  unfold evalCopyInputAt; dsimp only; split <;> [rfl; simp [hOC, hOutOC]]

section CopyEdgeWrapHelpers
variable {ctx : SimCtx} {env env0 : Env} {st st' : RuntimeState}
private theorem copyEdge_execCopyStmt_agreeOn {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    {o : FuncOutput} {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {srcFinalBuf dstFinalBuf : BufferVal} {padBuf? : Option BufferVal}
    (hAg : ∀ v : Var, v.id < ctx.al.nextVarId → env0 v = env v) :
    let srcX := sinp.bounds.map (fun iv => iv.min.getD (.const 0))
    execCopyStmt ctx.opEnv.exprFns (fun _ => true) env0 st srcFinalBuf srcX dstFinalBuf o.dims padBuf? =
    execCopyStmt ctx.opEnv.exprFns (fun _ => true) env st srcFinalBuf srcX dstFinalBuf o.dims padBuf? := by
  obtain ⟨_, _, _, hInpP, _⟩ := sanInput_info ctx.ha hsf hsinp
  have hPts := ((ctx.ha.sanFuncs_props sf hsf).copyProps copyOp isPadded hk).point_bounds sinp hsinp
  refine execCopyStmt_agreeOn fun c s => evalIntExprList_agreeOn _ _ s _ fun w hw =>
    bindOutputCoords_agreeOn_scope0 (fun v hv => hAg v (okVar_lt_al hv)) o.dims c w ?_
  have hMem : ∀ es, exprMentionsVarList w es = true → ∃ e ∈ es, exprMentionsVar w e = true := by
    intro es; induction es with | nil => simp [exprMentionsVarList] | cons _ _ ih => simp [exprMentionsVarList]; rintro (h | h) <;> [exact Or.inl h; exact Or.inr (ih h)]
  obtain ⟨_, hM, hwE⟩ := hMem _ hw; obtain ⟨iv, hiv, rfl⟩ := List.mem_map.mp hM
  obtain ⟨e, hm, _⟩ := hPts iv hiv; rw [hm, Option.getD_some] at hwE; exact ((hInpP.bounds_safe iv hiv).1 e hm).2.2 w hwE
private theorem copyEdge_sym_bounds {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {o : FuncOutput} (ho : sf.orig.outputs = [o]) {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs) :
    (inputSymForUse ctx.ap sinp.orig.buffer).id < ctx.al.nextVarId ∧ o.buffer.id < ctx.al.nextVarId ∧
    BoxSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) sinp.inputCrop ∧
    BoxSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) sinp.outputCrop ∧
    isPureExprOptList sinp.outputSlice = true ∧
    (∀ v, exprMentionsVarOptList v sinp.outputSlice = true → OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v) := by
  have hv := ctx.ha.resolved_valid; have hfMem := (ctx.ha.sanFuncs_props sf hsf).orig_mem
  obtain ⟨_, _, _, hInpP, hSinpMemOrig⟩ := sanInput_info ctx.ha hsf hsinp
  obtain ⟨bs, hfbs, _⟩ := hv.funcs_inputs_valid sf.orig hfMem sinp.orig hSinpMemOrig; have hbsM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbs
  obtain ⟨bd, hfbd, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho]); have hbdM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbd
  exact ⟨Nat.lt_of_lt_of_le (hbsM.2 ▸ inputSymForUse_lt_nextVarId ctx.ha hbsM.1) (Nat.le_trans ctx.hf.nextVarId_ge ctx.hal.nextVarId_ge),
    Nat.lt_of_lt_of_le (hbdM.2 ▸ bufSym_lt_nextVarId ctx.ha hbdM.1) (Nat.le_trans ctx.hf.nextVarId_ge ctx.hal.nextVarId_ge),
    hInpP.inputCrop_safe, hInpP.outputCrop_safe, hInpP.outputSlice_safe.1, hInpP.outputSlice_safe.2.2⟩
section OptCropWrap
variable {flag : Bool} {viewV srcV : Var} {box : BoxExpr} {body : Stmt} {srcBuf : BufferVal}
  (hV : ctx.al.nextVarId ≤ viewV.id) (hAg : ∀ v : Var, v.id < ctx.al.nextVarId → env0 v = env v)
  (hLk : env0.lookupBuf srcV = some srcBuf) (hSafe : BoxSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) box)
include hV hAg hLk hSafe
private theorem peel_optCrop (hEv : EvalStmt ctx.rtEnv env0 st (if flag then .cropBuffer viewV srcV box body else body) (.ok st')) :
    ∃ (env1 : Env) (eb? : Option (List (Option Int × Option Int))) (buf1 : BufferVal),
      (∀ v : Var, v.id < ctx.al.nextVarId → env1 v = env v) ∧ (∀ v : Var, v ≠ viewV → env1 v = env0 v) ∧
      env1.lookupBuf (if flag then viewV else srcV) = some buf1 ∧
      (if flag then ∃ eb, eb? = some eb ∧ evalPureBox ctx.opEnv.exprFns env box = .ok eb ∧ buf1 = srcBuf.cropBuffer eb else eb? = none ∧ buf1 = srcBuf) ∧
      EvalStmt ctx.rtEnv env1 st body (.ok st') := by
  cases flag with
  | false => exact ⟨env0, none, srcBuf, hAg, fun _ _ => rfl, hLk, ⟨rfl, rfl⟩, hEv⟩
  | true =>
    simp only [↓reduceIte] at hEv ⊢; cases hEv with | cropBuffer hL hB hBody =>
      rw [hLk, Option.some.injEq] at hL; subst hL; rw [ctx.hRef.exprFns_eq] at hB
      obtain ⟨hP, rfl⟩ := (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_scope hSafe)).mp hB
      rw [evalPureBox_agreeOn_scope hSafe (fun v hv => hAg v (okVar_lt_al hv))] at hP
      exact ⟨env0.set viewV (.buf (srcBuf.cropBuffer _)), some _, srcBuf.cropBuffer _,
        fun v hv => by rw [env_set_fresh_eq hV hv]; exact hAg v hv, fun _ hne => Env.set_ne env0 _ hne, env_lookupBuf_set_same .., ⟨_, rfl, hP, rfl⟩, hBody⟩
private theorem mk_optCrop {eb : List (Option Int × Option Int)} (hEv : evalPureBox ctx.opEnv.exprFns env box = .ok eb)
    (hBody : ∀ env1, (∀ v : Var, v.id < ctx.al.nextVarId → env1 v = env v) → (∀ v : Var, v ≠ viewV → env1 v = env0 v) →
      env1.lookupBuf (if flag then viewV else srcV) = some (if flag then srcBuf.cropBuffer eb else srcBuf) →
      EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env1 st body (.ok st')) :
    EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env0 st (if flag then .cropBuffer viewV srcV box body else body) (.ok st') := by
  cases flag with
  | false => exact hBody env0 hAg (fun _ _ => rfl) hLk
  | true =>
    simp only [↓reduceIte]
    have hEv' : evalOptIntervalList ctx.rtEnv.exprFns (fun _ => true) env0 st box = .ok (eb, st) := by
      rw [ctx.hRef.exprFns_eq]; exact (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_scope hSafe)).mpr
        ⟨by rw [evalPureBox_agreeOn_scope hSafe (fun v hv => hAg v (okVar_lt_al hv))]; exact hEv, rfl⟩
    exact EvalStmtValid.cropBuffer hLk hEv' (hBody (env0.set viewV (.buf (srcBuf.cropBuffer eb)))
      (fun v hv => by rw [env_set_fresh_eq hV hv]; exact hAg v hv) (fun _ hne => Env.set_ne env0 _ hne) (env_lookupBuf_set_same ..))
end OptCropWrap
end CopyEdgeWrapHelpers

/-- Inversion of `EvalStmt ... (emitCopyEdge ...) (.ok st')`: peels the 3 optional view wrappers cleanly. -/
theorem emitCopyEdge_inv {ctx : SimCtx} {env : Env} {st st' : RuntimeState}
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {padSym? : Option Var}
    {srcBuf0 dstBuf0 : BufferVal} {padBuf? : Option BufferVal}
    (hLkSrc : env.lookupBuf (inputSymForUse ctx.ap sinp.orig.buffer) = some srcBuf0)
    (hLkDst : env.lookupBuf o.buffer = some dstBuf0)
    (hLkPad : match padSym? with
      | none => padBuf? = none
      | some pv => ∃ pb, env.lookupBuf (inputSymForUse ctx.ap pv) = some pb ∧ padBuf? = some pb ∧
          (inputSymForUse ctx.ap pv).id < ctx.al.nextVarId)
    (hEval : EvalStmt ctx.rtEnv env st (emitCopyEdge ctx.al copyOp o sinp padSym?) (.ok st')) :
    let dstRank := (ctx.ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
    let hasInCrop := !edgeInputCropImplied o dstRank sinp.orig
    let hasOutCrop := sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
    let hasOutSlice := sinp.outputSlice.any Option.isSome
    let srcX := sinp.bounds.map (fun iv => iv.min.getD (.const 0))
    ∃ (inCropBox? : Option (List (Option Int × Option Int)))
      (outCropBox : List (Option Int × Option Int))
      (sliceVals : List (Option Int))
      (srcFinalBuf dstAfterCropBuf dstFinalBuf : BufferVal),
      (if hasInCrop then
        ∃ ib, inCropBox? = some ib ∧ evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok ib ∧
          srcFinalBuf = srcBuf0.cropBuffer ib
       else inCropBox? = none ∧ srcFinalBuf = srcBuf0) ∧
      evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok outCropBox ∧
      (if hasOutCrop then dstAfterCropBuf = dstBuf0.cropBuffer outCropBox
       else dstAfterCropBuf = dstBuf0 ∧ ∀ c, MathBuf.CoordInOptBox outCropBox c) ∧
      evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} sinp.outputSlice = .ok (sliceVals, {}) ∧
      (if hasOutSlice then dstFinalBuf = dstAfterCropBuf.sliceBuffer sliceVals
       else dstFinalBuf = dstAfterCropBuf ∧ sinp.outputSlice.all Option.isNone = true ∧
         sliceVals = List.replicate sinp.outputSlice.length none) ∧
      execCopyStmt ctx.opEnv.exprFns (fun _ => true) env st srcFinalBuf srcX dstFinalBuf o.dims padBuf? = .ok st' := by
  intro dstRank hasInCrop hasOutCrop hasOutSlice srcX
  obtain ⟨hSrcLt, hDstLt, hICSafe, hOCSafe, hSlPure, hSlVars⟩ := copyEdge_sym_bounds hsf ho hsinp
  let srcFinal := if hasInCrop then ⟨ctx.al.nextVarId⟩ else inputSymForUse ctx.ap sinp.orig.buffer; let dstAfterCrop := if hasOutCrop then ⟨ctx.al.nextVarId + 1⟩ else o.buffer
  let s0 : Stmt := .copyStmt copyOp srcFinal srcX (if hasOutSlice then ⟨ctx.al.nextVarId + 2⟩ else dstAfterCrop) o.dims (padSym?.map (inputSymForUse ctx.ap))
  let s1 : Stmt := if hasOutSlice then .sliceBuffer ⟨ctx.al.nextVarId + 2⟩ dstAfterCrop sinp.outputSlice s0 else s0; let s2 : Stmt := if hasOutCrop then .cropBuffer ⟨ctx.al.nextVarId + 1⟩ o.buffer sinp.outputCrop s1 else s1
  change EvalStmt ctx.rtEnv env st (if hasInCrop then .cropBuffer ⟨ctx.al.nextVarId⟩ (inputSymForUse ctx.ap sinp.orig.buffer) sinp.inputCrop s2 else s2) (.ok st') at hEval
  obtain ⟨env1, inCropBox?, srcFinalBuf, hAg1, _, hLkSrc1, hICSpec, hEv1⟩ := peel_optCrop (Nat.le_refl _) (fun _ _ => rfl) hLkSrc hICSafe hEval
  obtain ⟨env2, _, dstAfterCropBuf, hAg2, hNe2, hLkDst2, hOCSpec', hEv2⟩ := peel_optCrop (by simp) hAg1 (by unfold Env.lookupBuf; rw [hAg1 o.buffer hDstLt]; exact hLkDst) hOCSafe hEv1
  obtain ⟨outCropBox, hEvOC, hOCSpec⟩ : ∃ outCropBox, evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok outCropBox ∧
      (if hasOutCrop then dstAfterCropBuf = dstBuf0.cropBuffer outCropBox else dstAfterCropBuf = dstBuf0 ∧ ∀ c, MathBuf.CoordInOptBox outCropBox c) := by
    cases hOC : hasOutCrop with
    | true => simp only [hOC, ↓reduceIte] at hOCSpec' ⊢; obtain ⟨eb, _, hEv, hB⟩ := hOCSpec'; exact ⟨eb, hEv, hB⟩
    | false => simp only [hOC, Bool.false_eq_true, ↓reduceIte] at hOCSpec' ⊢; obtain ⟨eOC, hEv, hAll⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := env) (all_unconstrained_of_any_false hOC); exact ⟨eOC, hEv, hOCSpec'.2, hAll⟩
  have hExecOf : ∀ env3 dstFinalBuf, (∀ v : Var, v.id < ctx.al.nextVarId → env3 v = env v) → (∀ v, v ≠ ⟨ctx.al.nextVarId + 2⟩ → env3 v = env2 v) →
      env3.lookupBuf (if hasOutSlice then ⟨ctx.al.nextVarId + 2⟩ else dstAfterCrop) = some dstFinalBuf → EvalStmt ctx.rtEnv env3 st s0 (.ok st') →
      execCopyStmt ctx.opEnv.exprFns (fun _ => true) env st srcFinalBuf srcX dstFinalBuf o.dims padBuf? = .ok st' := by
    intro env3 dstFinalBuf hAg3 hNe3 hLkDst3 hEv3
    have hLkSrc3 : env3.lookupBuf srcFinal = some srcFinalBuf := by
      unfold Env.lookupBuf; rw [hNe3 _ (by dsimp [srcFinal]; split <;> var_omega), hNe2 _ (by dsimp [srcFinal]; split <;> var_omega)]; exact hLkSrc1
    dsimp only [s0] at hEv3; cases hEv3 with | copy_ok hLS hLD hLP hExec =>
      rename_i pb3; rw [hLkSrc3, Option.some.injEq] at hLS; subst hLS; rw [hLkDst3, Option.some.injEq] at hLD; subst hLD
      have hPadEq : padBuf? = pb3 := by
        cases padSym? with
        | none => simp at hLkPad hLP; exact hLkPad.trans hLP.symm
        | some pv => obtain ⟨pb, hpb, rfl, hpvLt⟩ := hLkPad; simp only [Option.map_some] at hLP; obtain ⟨pb', hpb', rfl⟩ := hLP; unfold Env.lookupBuf at hpb hpb'; rw [hAg3 _ hpvLt, hpb] at hpb'; simp_all
      rw [← hPadEq, ctx.hRef.exprFns_eq, copyEdge_execCopyStmt_agreeOn hsf hk hsinp hAg3] at hExec; exact hExec
  cases hOS : hasOutSlice with
  | false =>
    simp only [s1, hOS, Bool.false_eq_true, ↓reduceIte] at hEv2 ⊢; have hN := all_isNone_of_any_isSome_false hOS
    exact ⟨inCropBox?, outCropBox, _, srcFinalBuf, dstAfterCropBuf, dstAfterCropBuf, hICSpec, hEvOC, hOCSpec, evalOptIntExprList_of_all_none hN, ⟨rfl, hN, rfl⟩, hExecOf env2 dstAfterCropBuf hAg2 (fun _ _ => rfl) (by simpa [hOS] using hLkDst2) hEv2⟩
  | true =>
    simp only [s1, hOS, ↓reduceIte] at hEv2 ⊢; cases hEv2 with | sliceBuffer hL hS hBody =>
      rw [hLkDst2, Option.some.injEq] at hL; subst hL; rw [ctx.hRef.exprFns_eq] at hS
      obtain ⟨hP, rfl⟩ := (evalOptIntExprList_of_pure_ok_iff hSlPure).mp hS
      rw [evalOptIntExprList_agreeOn _ _ {} _ (fun v hv => hAg2 v (okVar_lt_al (hSlVars v hv)))] at hP
      exact ⟨inCropBox?, outCropBox, _, srcFinalBuf, dstAfterCropBuf, dstAfterCropBuf.sliceBuffer _, hICSpec, hEvOC, hOCSpec, hP, rfl,
        hExecOf (env2.set ⟨ctx.al.nextVarId + 2⟩ (.buf _)) _ (fun v hv => by rw [env_set_fresh_eq (by simp) hv]; exact hAg2 v hv) (fun _ hne => Env.set_ne env2 _ hne) (by simp [hOS, env_lookupBuf_set_same]) hBody⟩

/-- `dropSlicedCoords` depends only on which indices are `some _`. -/
theorem dropSlicedCoords_eq_of_shape {s₁ s₂ : List (Option Expr)} (c : Coord)
    (hSh : ∀ d : Nat, (s₁[d]?.bind id).isSome = (s₂[d]?.bind id).isSome) :
    dropSlicedCoords s₁ c = dropSlicedCoords s₂ c := by
  unfold dropSlicedCoords; congr 1; funext ⟨_, d⟩; dsimp only; have h := hSh d
  rcases h1 : s₁[d]? with _ | _ | _ <;> rcases h2 : s₂[d]? with _ | _ | _ <;> simp_all

/-- `(xs.map g).mapM f = xs.mapM (fun x => f (g x))` for `Except`. -/
theorem mapM_map_except {α β γ ε : Type} (f : β → Except ε γ) (g : α → β) (xs : List α) :
    (xs.map g).mapM f = xs.mapM (fun x => f (g x)) := list_mapM_map_except f g xs

/-- Point-box `evalPureBox` agrees with `(bs.map (·.min.getD 0)).mapM (evalPureInt ...)`. -/
theorem pointBox_eval_iff_mapM {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {bs : BoxExpr} {cs : Coord},
      (∀ iv ∈ bs, ∃ e, iv.min = some e ∧ iv.max = some e) →
      (evalPureBox fnEnv ρ bs = .ok (cs.map fun v => (some v, some v)) ↔
       (bs.map fun iv => iv.min.getD (.const 0)).mapM (evalPureInt fnEnv ρ) = .ok cs) := by
  intro bs cs hp; rw [evalPureBox_eq_ok_iff, list_mapM_map_except, list_mapM_except_ok_iff]; simp only [List.length_map, List.getElem?_map]
  constructor <;> rintro ⟨hlen, hget⟩ <;> refine ⟨hlen, fun i iv y hiv hy => ?_⟩
  · obtain ⟨e, hm, _⟩ := hp iv (List.mem_of_getElem? hiv); have h := hget i iv (some y, some y) hiv (by rw [hy]; rfl); rw [evalPureInterval_iff] at h; simpa [hm, OptEndpointEval] using h.1
  · cases hv : cs[i]? with | none => simp [hv] at hy | some v =>
      simp only [hv, Option.map_some, Option.some.injEq] at hy; subst y
      obtain ⟨e, hm, hM⟩ := hp iv (List.mem_of_getElem? hiv); have h := hget i iv v hiv hv; rw [hm, Option.getD_some] at h
      rw [evalPureInterval_iff]; exact ⟨by simp [hm, OptEndpointEval, h], by simp [hM, OptEndpointEval, h]⟩

/-- Every point box `[v_d, v_d]` evaluated from `cs` contains `cs`. -/
theorem pointBox_coordInOptBox (cs : Coord) :
    MathBuf.CoordInOptBox (cs.map fun v => (some v, some v)) cs := by
  intro d lo? hi? hget; rw [List.getElem?_map] at hget
  cases hc : cs[d]? with | none => simp [hc] at hget | some v => simp only [hc, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hget; rcases hget with ⟨rfl, rfl⟩; simp [List.getD_eq_getElem?_getD, hc]

/-- Bridge `mapM (evalPureInt ...)` to the `Option`-returning `mapM` in `evalCopyInputAt`. -/
theorem pointBox_optMapM_of_mapM {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {bs : BoxExpr} {cs : Coord},
      (∀ iv ∈ bs, ∃ e, iv.min = some e) →
      (bs.map fun iv => iv.min.getD (.const 0)).mapM (evalPureInt fnEnv ρ) = .ok cs →
      bs.mapM (fun iv => match iv.min with | some e => (evalPureInt fnEnv ρ e).toOption | none => none) = some cs := by
  intro bs cs hp h; rw [list_mapM_map_except, list_mapM_except_ok_iff] at h; rw [list_mapM_option_eq_some_iff]
  refine ⟨h.1, fun i iv v hiv hv => ?_⟩; obtain ⟨e, hm⟩ := hp iv (List.mem_of_getElem? hiv); have he := h.2 i iv v hiv hv; rw [hm, Option.getD_some] at he; simp [hm, he, Except.toOption]

/-- Construction counterpart of `emitCopyEdge_inv` for Completeness. -/
theorem emitCopyEdge_mk {ctx : SimCtx} {env : Env} {st st' : RuntimeState}
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {padSym? : Option Var}
    {srcBuf0 dstBuf0 : BufferVal} {padBuf? : Option BufferVal}
    (hLkSrc : env.lookupBuf (inputSymForUse ctx.ap sinp.orig.buffer) = some srcBuf0)
    (hLkDst : env.lookupBuf o.buffer = some dstBuf0)
    (hLkPad : match padSym? with
      | none => padBuf? = none
      | some pv => ∃ pb, env.lookupBuf (inputSymForUse ctx.ap pv) = some pb ∧ padBuf? = some pb ∧
          (inputSymForUse ctx.ap pv).id < ctx.al.nextVarId)
    {inCropBox : List (Option Int × Option Int)}
    {outCropBox : List (Option Int × Option Int)}
    {sliceVals : List (Option Int)}
    (hEvIC : evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok inCropBox)
    (hEvOC : evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok outCropBox)
    (hEvOS : evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} sinp.outputSlice = .ok (sliceVals, {}))
    (hExec :
      let dstRank := (ctx.ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
      let hasInCrop := !edgeInputCropImplied o dstRank sinp.orig
      let hasOutCrop := sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
      let hasOutSlice := sinp.outputSlice.any Option.isSome
      let srcFinalBuf := if hasInCrop then srcBuf0.cropBuffer inCropBox else srcBuf0
      let dstAfterCropBuf := if hasOutCrop then dstBuf0.cropBuffer outCropBox else dstBuf0
      let dstFinalBuf := if hasOutSlice then dstAfterCropBuf.sliceBuffer sliceVals else dstAfterCropBuf
      let srcX := sinp.bounds.map (fun iv => iv.min.getD (.const 0))
      execCopyStmt ctx.opEnv.exprFns (fun _ => true) env st srcFinalBuf srcX dstFinalBuf o.dims padBuf? = .ok st') :
    EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env st (emitCopyEdge ctx.al copyOp o sinp padSym?) (.ok st') := by
  obtain ⟨hSrcLt, hDstLt, hICSafe, hOCSafe, hSlPure, hSlVars⟩ := copyEdge_sym_bounds hsf ho hsinp
  let hasInCrop := !edgeInputCropImplied o ((ctx.ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
  let hasOutCrop := sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome); let hasOutSlice := sinp.outputSlice.any Option.isSome
  let srcFinal := if hasInCrop then ⟨ctx.al.nextVarId⟩ else inputSymForUse ctx.ap sinp.orig.buffer; let dstAfterCrop := if hasOutCrop then ⟨ctx.al.nextVarId + 1⟩ else o.buffer
  let s0 : Stmt := .copyStmt copyOp srcFinal (sinp.bounds.map fun iv => iv.min.getD (.const 0)) (if hasOutSlice then ⟨ctx.al.nextVarId + 2⟩ else dstAfterCrop) o.dims (padSym?.map (inputSymForUse ctx.ap))
  let s1 : Stmt := if hasOutSlice then .sliceBuffer ⟨ctx.al.nextVarId + 2⟩ dstAfterCrop sinp.outputSlice s0 else s0; let s2 : Stmt := if hasOutCrop then .cropBuffer ⟨ctx.al.nextVarId + 1⟩ o.buffer sinp.outputCrop s1 else s1
  change EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env st (if hasInCrop then .cropBuffer ⟨ctx.al.nextVarId⟩ (inputSymForUse ctx.ap sinp.orig.buffer) sinp.inputCrop s2 else s2) (.ok st')
  apply mk_optCrop (Nat.le_refl _) (fun _ _ => rfl) hLkSrc hICSafe hEvIC; intro env1 hAg1 _ hLkSrc1
  apply mk_optCrop (by simp) hAg1 (by unfold Env.lookupBuf; rw [hAg1 o.buffer hDstLt]; exact hLkDst) hOCSafe hEvOC; intro env2 hAg2 hNe2 hLkDst2
  have hMk0 : ∀ env3, (∀ v : Var, v.id < ctx.al.nextVarId → env3 v = env v) → (∀ v, v ≠ ⟨ctx.al.nextVarId + 2⟩ → env3 v = env2 v) →
      env3.lookupBuf (if hasOutSlice then ⟨ctx.al.nextVarId + 2⟩ else dstAfterCrop) =
        some (if hasOutSlice then (if hasOutCrop then dstBuf0.cropBuffer outCropBox else dstBuf0).sliceBuffer sliceVals else if hasOutCrop then dstBuf0.cropBuffer outCropBox else dstBuf0) →
      EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env3 st s0 (.ok st') := fun env3 hAg3 hNe3 hLkDst3 => by
    apply EvalStmtValid.copy_ok (by unfold Env.lookupBuf; rw [hNe3 _ (by dsimp [srcFinal]; split <;> var_omega), hNe2 _ (by dsimp [srcFinal]; split <;> var_omega)]; exact hLkSrc1) hLkDst3
    · cases padSym? with | none => exact hLkPad | some pv => obtain ⟨pb, hpb, rfl, hpvLt⟩ := hLkPad; exact ⟨pb, by unfold Env.lookupBuf; rw [hAg3 _ hpvLt]; exact hpb, rfl⟩
    · rw [ctx.hRef.exprFns_eq, copyEdge_execCopyStmt_agreeOn hsf hk hsinp hAg3]; exact hExec
  cases hOS : hasOutSlice with
  | false => simp only [s1, hOS, Bool.false_eq_true, ↓reduceIte]; exact hMk0 env2 hAg2 (fun _ _ => rfl) (by simpa [hOS] using hLkDst2)
  | true =>
    simp only [s1, hOS, ↓reduceIte]
    have hEvS : evalOptIntExprList ctx.rtEnv.exprFns (fun _ => true) env2 st sinp.outputSlice = .ok (sliceVals, st) := by
      rw [ctx.hRef.exprFns_eq]; exact (evalOptIntExprList_of_pure_ok_iff hSlPure).mpr ⟨by rw [evalOptIntExprList_agreeOn _ _ {} _ (fun v hv => hAg2 v (okVar_lt_al (hSlVars v hv)))]; exact hEvOS, rfl⟩
    exact EvalStmtValid.sliceBuffer hLkDst2 hEvS (hMk0 (env2.set ⟨ctx.al.nextVarId + 2⟩ (.buf _))
      (fun v hv => by rw [env_set_fresh_eq (by simp) hv]; exact hAg2 v hv) (fun _ hne => Env.set_ne env2 _ hne) (by simp [hOS, env_lookupBuf_set_same]))

/-- `cropBuffer` properties for copy-edge source buffer `srcBuf0` when `edgeInputCropImplied = false`. -/
theorem srcBuf_cropBuffer_props {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    {bd : BufferExpr} (hfbd : ctx.spec.findBuffer? o.buffer = some bd)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    (hPadSrc : isPadded = true → ∃ padInp, sf.inputs = [sinp, padInp])
    (hNotImp : edgeInputCropImplied o bd.dims.length sinp.orig = false)
    {bs : BufferExpr} {srcBuf0 : BufferVal}
    (hfbs : ctx.spec.findBuffer? sinp.orig.buffer = some bs)
    (hSrcRk : srcBuf0.rank = bs.dims.length)
    (hSrcCls :
      (∃ k : Nat, ctx.spec.inputs[k]? = some sinp.orig.buffer ∧ ctx.inBufs[k]? = some srcBuf0) ∨
      (∃ cb : ConstBuffer, bs.constant = some cb ∧ srcBuf0 = BufferVal.ofConst cb) ∨
      (IsInternalBuf ctx.spec bs ∧ ∃ info, live bs.sym = some info ∧ srcBuf0 = info.fullBuf))
    {icBox : List (Option Int × Option Int)}
    (hEvIC : evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok icBox) :
    icBox.length ≤ srcBuf0.rank ∧
    (∀ (d : Nat) (lo? hi? : Option Int), icBox[d]? = some (lo?, hi?) →
      (lo?.isSome || hi?.isSome) = true → (srcBuf0.dim d).stride ≠ 0) ∧
    (∀ x, (srcBuf0.cropBuffer icBox).ContainsCoord x ↔ srcBuf0.ContainsCoord x ∧ MathBuf.CoordInOptBox icBox x) ∧
    (∀ x, (srcBuf0.cropBuffer icBox).ContainsCoord x →
      (srcBuf0.cropBuffer icBox).backing = srcBuf0.backing ∧
      ∀ h : Heap, h.readBuf (srcBuf0.cropBuffer icBox) x = h.readBuf srcBuf0 x) := by
  have hv := ctx.ha.resolved_valid; have hSfP := ctx.ha.sanFuncs_props sf hsf; have hfMem := hSfP.orig_mem
  obtain ⟨_, _, _, hInpP, hSinpMemOrig⟩ := sanInput_info ctx.ha hsf hsinp; have hbsMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbs
  have hICLen : icBox.length ≤ srcBuf0.rank := by
    have := (evalPureBox_getElem?_ok hEvIC).1; obtain ⟨bs', hfbs', _, _, _, _, _⟩ := hv.funcs_inputs_valid sf.orig hfMem sinp.orig hSinpMemOrig
    rw [hfbs, Option.some.injEq] at hfbs'; subst bs'; have := hInpP.inputCrop_len; rw [← hInpP.orig_eq] at this; omega
  have hICStr : ∀ (d : Nat) (lo? hi? : Option Int), icBox[d]? = some (lo?, hi?) → (lo?.isSome || hi?.isSome) = true → (srcBuf0.dim d).stride ≠ 0 := by
    intro d lo? hi? hd hCon
    rcases hSrcCls with ⟨_, hkIn, _⟩ | ⟨cb, hcb, rfl⟩ | ⟨hIntS, info, hLv, rfl⟩
    · simp [(hv.copy_inCrop_valid sf.orig hfMem copyOp isPadded hk o bd ho hfbd sinp.orig hSinpMemOrig).1 (List.mem_of_getElem? hkIn)] at hNotImp
    · have hStrCb := ((hv.copy_inCrop_valid sf.orig hfMem copyOp isPadded hk o bd ho hfbd sinp.orig hSinpMemOrig).2 bs cb hfbs hcb).resolve_left (by simp [hNotImp])
      have hdLt : d < sinp.inputCrop.length := by have := (List.getElem?_eq_some_iff.mp hd).1; have := (evalPureBox_getElem?_ok hEvIC).1; omega
      have hdOrig : d < sinp.orig.inputCrop.length := by have := hInpP.inputCrop_len; rw [hInpP.orig_eq]; omega
      rcases hStrCb d sinp.orig.inputCrop[d] (List.getElem?_eq_getElem hdOrig) with hU | hNe0
      · have hEqD := hInpP.eval_inputCrop_dim ctx.hSan d sinp.inputCrop[d] sinp.orig.inputCrop[d] (List.getElem?_eq_getElem hdLt) (by rw [← hInpP.orig_eq]; exact List.getElem?_eq_getElem hdOrig)
        obtain ⟨oi, hGetO, hEvO⟩ := (evalPureBox_getElem?_ok hEvIC).2 d sinp.inputCrop[d] (List.getElem?_eq_getElem hdLt)
        rw [hd, Option.some.injEq] at hGetO; subst oi; simp only [isUnconstrainedInterval, Bool.and_eq_true, Option.isNone_iff_eq_none] at hU
        cases hm : sinp.inputCrop[d].min <;> cases hM : sinp.inputCrop[d].max <;> simp_all [evalPureInterval, bind, Except.bind]; rcases hEvO with ⟨rfl, rfl⟩; simp at hCon
      · exact hNe0
    · have hLP := hInv.hLiveProps bs info (hbsMem.2 ▸ hfbs) hLv
      have hdLt : d < info.fullBuf.dims.length := by have := (List.getElem?_eq_some_iff.mp hd).1; unfold BufferVal.rank at hICLen; omega
      by_cases hExtRo : info.rootSym ∈ ctx.spec.inputs ∨ ∃ rb, ctx.spec.findBuffer? info.rootSym = some rb ∧ rb.constant.isSome = true
      · exfalso; obtain ⟨hNoPadSrc, hNoUnp⟩ := isSrcOfUnsafeCopyForExtRoot_false_imp (ctx.extRoot_not_unsafeCopy hIntS (hLP.hRootSym ▸ hExtRo))
        cases isPadded with
        | true =>
          obtain ⟨padInp, hInpsEq⟩ := hPadSrc rfl
          rcases hOIns : sf.orig.inputs with _ | ⟨s0, sr⟩
          · have := hSfP.inputs_len; simp [hInpsEq, hOIns] at this
          · exact hNoPadSrc sf.orig hfMem copyOp s0 sr hk hOIns ((hSfP.inputProps 0 sinp s0 (by simp [hInpsEq]) (by simp [hOIns])).orig_eq ▸ hbsMem.2.symm)
        | false => have hImp := (hNoUnp sf.orig hfMem copyOp o hk ho sinp.orig hSinpMemOrig hbsMem.2.symm).2; simp [hfbd, hNotImp] at hImp
      · push Not at hExtRo
        have hNC : ∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true := fun rb hfrb => by cases h0 : rb.constant <;> [rfl; exact absurd (by simp [h0]) (hExtRo.2 rb hfrb)]
        simp only [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdLt, Option.getD_some]; exact (hLP.hMutable hExtRo.1 hNC).full_nonBroadcast _ (List.getElem_mem hdLt)
  obtain ⟨hCont, hBk⟩ := cropBuffer_containsCoord_and_backing hICLen hICStr
  exact ⟨hICLen, hICStr, hCont, fun x hx => ⟨hBk x hx, fun h => cropBuffer_readBuf_eq h hICLen hICStr hx⟩⟩

/-- Evaluate a pure `List (Option Expr)` whenever every `some e` evaluates to an `Int`. -/
theorem evalOptIntExprList_of_all_ok {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {xs : List (Option Expr)},
      isPureExprOptList xs = true →
      (∀ s? ∈ xs, ∀ e, s? = some e → ∃ v : Int, evalPureInt fnEnv ρ e = .ok v) →
      ∃ vs : List (Option Int), evalOptIntExprList fnEnv (fun _ => false) ρ {} xs = .ok (vs, {})
  | [], _, _ => ⟨[], by simp [evalOptIntExprList]⟩
  | none :: _, hp, hall => by simp only [isPureExprOptList] at hp; obtain ⟨vr, hvr⟩ := evalOptIntExprList_of_all_ok hp (fun x hx => hall x (List.mem_cons_of_mem _ hx)); exact ⟨none :: vr, by simp [evalOptIntExprList, hvr, bind, Except.bind]⟩
  | some e :: _, hp, hall => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hp; obtain ⟨v, hv'⟩ := hall (some e) List.mem_cons_self e rfl
    obtain ⟨vr, hvr⟩ := evalOptIntExprList_of_all_ok hp.2 (fun x hx => hall x (List.mem_cons_of_mem _ hx))
    exact ⟨some v :: vr, by simp [evalOptIntExprList, evalExpr_of_evalPureInt (td := fun _ => false) (st := {}) hp.1 hv', hvr, bind, Except.bind]⟩

/-- `ap.findSanFunc? sf.orig.id = some sfE` forces `sfE = sf` whenever `sf ∈ ap.sanFuncs`. -/
theorem findSanFunc?_eq_of_mem {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sf sfE : SanitizedFunc}
    (hsf : sf ∈ ap.sanFuncs) (hFind : ap.findSanFunc? sf.orig.id = some sfE) :
    sfE = sf :=
  Option.some.inj (hFind.symm.trans ((list_find?_eq_some_of_nodup_key (key := fun x : SanitizedFunc => x.orig.id) ha.sanFuncs_nodup).mpr ⟨hsf, rfl⟩))

/-! #### Shared `CopyEdgeSetup` for `CopyEdgeSound` & `CopyEdgeComplete` (`StmtSpec` unification) -/

/-- Classification of a copy source or pad buffer in `SimInv`. -/
abbrev CopyBufCls (ctx : SimCtx) (live : LiveMap) (sym : Var) (b : BufferExpr) (bv : BufferVal) : Prop :=
  (∃ k : Nat, ctx.spec.inputs[k]? = some sym ∧ ctx.inBufs[k]? = some bv) ∨
  (∃ cb : ConstBuffer, b.constant = some cb ∧ bv = BufferVal.ofConst cb) ∨
  (IsInternalBuf ctx.spec b ∧ ∃ info, live b.sym = some info ∧ bv = info.fullBuf)
/-- Destination buffer properties shared by `CopyEdgeSound` and `CopyEdgeComplete`. -/
abbrev CopyDstProps (ctx : SimCtx) (live : LiveMap) (o : FuncOutput) (dstBuf0 : BufferVal) : Prop :=
  (∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some o.buffer ∧ ctx.outBufs[j]? = some ob0 ∧
    dstBuf0.rank = ob0.rank ∧ (dstBuf0.backing = ob0.backing ∨ dstBuf0.backing = .none) ∧
    (∀ c, dstBuf0.ContainsCoord c → dstBuf0.backing = ob0.backing ∧ ob0.ContainsCoord c ∧ dstBuf0.toAllocCoord c = ob0.toAllocCoord c) ∧
    NonBroadcast dstBuf0 ∧ CoordMapInRange dstBuf0 ∧
    (∀ id a, ob0.backing = .alloc id → ctx.st₀.heap.get? id = some a → InjectiveStorage dstBuf0 a.dims)) ∨
  (∃ b info, ctx.spec.findBuffer? o.buffer = some b ∧ IsInternalBuf ctx.spec b ∧ live b.sym = some info ∧ dstBuf0 = info.curBuf)
/-- Pad buffer lookup result packaged for `CopyEdgeSetup`. -/
abbrev CopyPadInfo (ctx : SimCtx) (env : Env) (live : LiveMap) (padSym? : Option Var) (padBuf? : Option BufferVal) : Prop :=
  match padSym? with
  | none => padBuf? = none
  | some pv => ∃ pb, env.lookupBuf (inputSymForUse ctx.ap pv) = some pb ∧ padBuf? = some pb ∧
      (inputSymForUse ctx.ap pv).id < ctx.al.nextVarId ∧ ∃ bp, ctx.spec.findBuffer? pv = some bp ∧ pb.rank = bp.dims.length ∧ CoordMapInRange pb ∧ CopyBufCls ctx live pv bp pb

/-- Shared resolved metadata, buffer lookups, mutability, disjointness, and purity facts for `emitCopyEdge`. -/
structure CopyEdgeSetup (ctx : SimCtx) (r : LoopRef) (env : Env) (live : LiveMap)
    (st : RuntimeState) (sf : SanitizedFunc) (copyOp : Option CopyOpId) (isPadded : Bool)
    (o : FuncOutput) (sinp : SanitizedFuncInput) (padSym? : Option Var) (dstBuf0 : BufferVal) where
  k : Nat
  hkI : sf.inputs[k]? = some sinp
  hkO : k < sf.orig.inputs.length
  hSfP : SanFuncProps ctx.spec ctx.ap sf
  hInpP : SanFuncInputProps ctx.spec ctx.ap sf sinp sf.orig.inputs[k]
  hSinpMemOrig : sinp.orig ∈ sf.orig.inputs
  bd : BufferExpr
  hfbd : ctx.spec.findBuffer? o.buffer = some bd
  hbdMem : bd ∈ ctx.spec.buffers ∧ bd.sym = o.buffer
  hDimsNd : o.dims.Nodup
  hInOutValid : ∀ inp ∈ sf.orig.inputs, inp.outputCrop.length ≤ bd.dims.length ∧ inp.outputSlice.length ≤ bd.dims.length ∧ ∀ d < o.dims.length, unslicedDim inp.outputSlice d < bd.dims.length
  hDstRootMut : ∀ b info, ctx.spec.findBuffer? o.buffer = some b → IsInternalBuf ctx.spec b → live b.sym = some info → info.rootSym ∉ ctx.spec.inputs ∧ ∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true
  hDstRootNotIn : ctx.al.forest.findRoot o.buffer ∉ ctx.spec.inputs
  hDstRankEq : dstBuf0.rank = bd.dims.length
  hDstNb : NonBroadcast dstBuf0
  hDstCM : CoordMapInRange dstBuf0
  hDstAlive : ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ → a₀.alive = true
  hDstBkAlloc : ∀ c0, dstBuf0.ContainsCoord c0 → ∃ dstId a₀, dstBuf0.backing = .alloc dstId ∧ st.heap.get? dstId = some a₀ ∧ a₀.alive = true
  bs : BufferExpr
  srcBuf0 : BufferVal
  hfbs : ctx.spec.findBuffer? sinp.orig.buffer = some bs
  hbsMem : bs ∈ ctx.spec.buffers ∧ bs.sym = sinp.orig.buffer
  hLkSrc : env.lookupBuf (inputSymForUse ctx.ap sinp.orig.buffer) = some srcBuf0
  hSrcRk : srcBuf0.rank = bs.dims.length
  hSrcCM : CoordMapInRange srcBuf0
  hSrcCls : CopyBufCls ctx live sinp.orig.buffer bs srcBuf0
  padBuf? : Option BufferVal
  hPadInfo : CopyPadInfo ctx env live padSym? padBuf?
  hLkPadSimple : match padSym? with | none => padBuf? = none | some pv => ∃ pb, env.lookupBuf (inputSymForUse ctx.ap pv) = some pb ∧ padBuf? = some pb ∧ (inputSymForUse ctx.ap pv).id < ctx.al.nextVarId
  hBufDisjOfRootNe : ∀ (inp' : FuncInput) (bv : BufferVal) (b' : BufferExpr), ctx.spec.findBuffer? inp'.buffer = some b' → ctx.al.forest.findRoot inp'.buffer ≠ ctx.al.forest.findRoot o.buffer → CopyBufCls ctx live inp'.buffer b' bv → ∀ dstId, dstBuf0.backing = .alloc dstId → bv.backing ≠ .alloc dstId
  hPadRootNe : ∀ pv, padSym? = some pv → ctx.al.forest.findRoot pv ≠ ctx.al.forest.findRoot o.buffer
  hPadDisjId : ∀ dstId, dstBuf0.backing = .alloc dstId → ∀ pb, padBuf? = some pb → pb.backing ≠ .alloc dstId
  hSrcRootOrAliasedPad : ctx.al.forest.findRoot sinp.orig.buffer ≠ ctx.al.forest.findRoot o.buffer ∨ (isPadded = true ∧ ∃ cE pE trE, (cE, pE, trE) ∈ ctx.al.forest.parentOf ∧ trE.copyFunc = sf.orig.id ∧ trE.isPadded = true)
  hPureSrcX : isPureExprList (sinp.bounds.map fun iv => iv.min.getD (.const 0)) = true

section CopyEdgeSetupSec
variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
  {sf : SanitizedFunc} {copyOp : Option CopyOpId} {isPadded : Bool} {o : FuncOutput} {sinp : SanitizedFuncInput} {padSym? : Option Var} {dstBuf0 : BufferVal}

/-- Construct `CopyEdgeSetup` once per copy edge for both Soundness and Completeness. -/
theorem prepareCopyEdge (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b → ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    (hsf : sf ∈ ctx.ap.sanFuncs) (hk : sf.orig.kind = .copy copyOp isPadded) (ho : sf.orig.outputs = [o])
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r) (hNotElimO : ctx.al.isEliminatedProducer o.buffer = false) (hsinp : sinp ∈ sf.inputs)
    (hNotElimEdge : isPadded = false → ∀ idx, sf.inputs[idx]? = some sinp → ctx.al.forest.isEliminatedEdge sf.orig.id idx = false)
    (hPadSpec : match padSym? with | none => isPadded = false | some pv => isPadded = true ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧ pv = padInp.orig.buffer)
    (hDstProps : CopyDstProps ctx live o dstBuf0) :
    Nonempty (CopyEdgeSetup ctx r env live st sf copyOp isPadded o sinp padSym? dstBuf0) := by
  have hv := ctx.ha.resolved_valid; have hSfP := ctx.ha.sanFuncs_props sf hsf; have hfMem := hSfP.orig_mem
  obtain ⟨k, hkO, hkI, hInpP, hSinpMemOrig⟩ := sanInput_info ctx.ha hsf hsinp
  obtain ⟨bd, hfbd, hDimsNd, _, _, hInOutValid⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
  have hbdMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbd
  have hDstRootMut : ∀ b info, ctx.spec.findBuffer? o.buffer = some b → IsInternalBuf ctx.spec b → live b.sym = some info →
      info.rootSym ∉ ctx.spec.inputs ∧ ∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true := fun b info hfb hInt hLv => by
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb; have hLP := hInv.hLiveProps b info (hbM.2 ▸ hfb) hLv
    obtain ⟨h1, h2⟩ := ctx.root_mutable_of_not_elim hInt (hbM.2 ▸ hNotElimO); exact ⟨hLP.hRootSym ▸ h1, hLP.hRootSym ▸ h2⟩
  have hDstCore : ctx.al.forest.findRoot o.buffer ∉ ctx.spec.inputs ∧ dstBuf0.rank = bd.dims.length ∧ NonBroadcast dstBuf0 ∧ CoordMapInRange dstBuf0 ∧
      (∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ → a₀.alive = true) ∧
      (∀ c0, dstBuf0.ContainsCoord c0 → ∃ dstId a₀, dstBuf0.backing = .alloc dstId ∧ st.heap.get? dstId = some a₀ ∧ a₀.alive = true) ∧
      (∀ dstId, dstBuf0.backing = .alloc dstId → ∃ bkD, bkD = .alloc dstId ∧
        ((∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some o.buffer ∧ ctx.outBufs[j]? = some ob0 ∧ bkD = ob0.backing) ∨
         (∃ bD infoD, ctx.spec.findBuffer? o.buffer = some bD ∧ live bD.sym = some infoD ∧ bkD = infoD.rootBacking))) := by
    rcases hDstProps with ⟨j, ob0, hj, hob0, hRk, hBkC, hContP, hNb, hCM, _⟩ | ⟨bD, infoD, hfbD, hIntD, hLvD, rfl⟩
    · refine ⟨(ctx.isMutableRoot_of_extOut (List.mem_of_getElem? hj)).1, hRk.trans (ctx.hOutRank j o.buffer bd ob0 hj hfbd hob0), hNb, hCM,
        fun _ _ hBk hG => by simpa [Heap.isLive, hG] using ctx.outBuf_isLive hInv.hFrame (List.mem_of_getElem? hob0) ((hBkC.resolve_right (fun hN => by rw [hN] at hBk; cases hBk)).symm.trans hBk),
        fun c0 hc0 => let ⟨hBkEq, hcOb0, _⟩ := hContP c0 hc0; let ⟨id0, a₀, hId0, hG, hAl⟩ := extOut_alloc_of_contains hInv (List.mem_of_getElem? hob0) hcOb0; ⟨id0, a₀, hBkEq.trans hId0, hG, hAl⟩,
        fun _ hBk => ⟨ob0.backing, (hBkC.resolve_right (fun hN => by rw [hN] at hBk; cases hBk)).symm.trans hBk, Or.inl ⟨j, ob0, hj, hob0, rfl⟩⟩⟩
    · rw [hfbd, Option.some.injEq] at hfbD; subst bD; have hLP := hInv.hLiveProps bd infoD (hbdMem.2 ▸ hfbd) hLvD
      obtain ⟨hNI, hNC⟩ := hDstRootMut bd infoD hfbd hIntD hLvD; have hMut := hLP.hMutable hNI hNC
      refine ⟨hbdMem.2 ▸ (ctx.root_mutable_of_not_elim hIntD (hbdMem.2 ▸ hNotElimO)).1, hMut.cur_rank, hMut.cur_nonBroadcast, hLP.hCurCM,
        fun _ _ hBk hG => by simpa [Heap.isLive, hG] using hInv.live_alloc_isLive (hbdMem.2 ▸ hfbd) hLvD ((hLP.hCurBacking.resolve_right (fun hN => by rw [hN] at hBk; cases hBk)).symm.trans hBk),
        fun c0 hc0 => by
          obtain ⟨hBkC, hcFull, _⟩ := hLP.hCurToFull c0 hc0; obtain ⟨_, hcRoot, _⟩ := hLP.hFullToRoot c0 hcFull
          cases hLP.hRoot with
          | internal _ _ id' hIR => obtain ⟨a₀, hG, hAl, _⟩ := hIR.alloc_alive; exact ⟨id', a₀, hBkC.trans hIR.rootBacking_eq, hG, hAl⟩
          | extOut _ _ hOR => obtain ⟨id0, a₀, hId0, hG, hAl⟩ := extOut_alloc_of_contains hInv (List.mem_of_getElem? hOR.outBuf_at) (hOR.rootBuf_eq ▸ hcRoot); exact ⟨id0, a₀, hBkC.trans (hOR.rootBacking_eq.trans hId0), hG, hAl⟩
          | extIn _ _ hInR => exact absurd (List.mem_of_getElem? hInR.input_at) hNI
          | constBuf rb _ hCR => have := hNC rb hCR.findBuffer; simp [hCR.constant_eq] at this,
        fun _ hBk => ⟨infoD.rootBacking, (hLP.hCurBacking.resolve_right (fun hN => by rw [hN] at hBk; cases hBk)).symm.trans hBk, Or.inr ⟨bd, infoD, hfbd, hLvD, rfl⟩⟩⟩
  obtain ⟨hDstRootNotIn, hDstRankEq, hDstNb, hDstCM, hDstAlive, hDstBkAlloc, hDstCls⟩ := hDstCore
  obtain ⟨bs, srcBuf0, hfbs, hLkSrc, hSrcRk, hSrcCM, _, hSrcCls⟩ := hInv.lookupCopyBuf hLiveComp hsf hComp hSinpMemOrig
  obtain ⟨padBuf?, hPadInfo⟩ : ∃ padBuf?, CopyPadInfo ctx env live padSym? padBuf? := by
    cases padSym? with
    | none => exact ⟨none, rfl⟩
    | some _ =>
      obtain ⟨_, padInp, hInpsEq, rfl⟩ := hPadSpec; have h1O : 1 < sf.orig.inputs.length := by have := hSfP.inputs_len; simp [hInpsEq] at this; omega
      obtain ⟨bp, pb, hfbp, hLkP, hPRk, hPCM, _, hPCls⟩ := hInv.lookupCopyBuf hLiveComp hsf hComp ((hSfP.inputProps 1 padInp sf.orig.inputs[1] (by simp [hInpsEq]) (List.getElem?_eq_getElem h1O)).orig_eq ▸ List.getElem_mem h1O)
      have hbpM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbp
      exact ⟨some pb, pb, hLkP, rfl, Nat.lt_of_lt_of_le (hbpM.2 ▸ inputSymForUse_lt_nextVarId ctx.ha hbpM.1) (Nat.le_trans ctx.hf.nextVarId_ge ctx.hal.nextVarId_ge), bp, hfbp, hPRk, hPCM, hPCls⟩
  have hBufDisjOfRootNe : ∀ (inp' : FuncInput) (bv : BufferVal) (b' : BufferExpr), ctx.spec.findBuffer? inp'.buffer = some b' →
      ctx.al.forest.findRoot inp'.buffer ≠ ctx.al.forest.findRoot o.buffer → CopyBufCls ctx live inp'.buffer b' bv → ∀ dstId, dstBuf0.backing = .alloc dstId → bv.backing ≠ .alloc dstId := fun inp' bv b' hfb' hNeRoot hCls' dstId hDstBk hSrcBk => by
    have hbM' := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb'; obtain ⟨bkD, hBkD, hClsD⟩ := hDstCls dstId hDstBk
    rcases hCls' with ⟨k', hk', hInK⟩ | ⟨_, _, rfl⟩ | ⟨_, info', hLv', rfl⟩
    · exact hInv.alloc_disj_of_root_ne hNeRoot (Or.inr hDstRootNotIn) (Or.inl ⟨k', bv, hk', hInK, rfl⟩) (Or.inr hClsD) hSrcBk hBkD
    · simp [BufferVal.ofConst] at hSrcBk
    · have hLP' := hInv.hLiveProps b' info' (hbM'.2 ▸ hfb') hLv'
      exact hInv.alloc_disj_of_root_ne hNeRoot (Or.inr hDstRootNotIn) (Or.inr (Or.inr ⟨b', info', hfb', hLv', rfl⟩)) (Or.inr hClsD) ((hLP'.hFullBacking.resolve_right (fun hN => by rw [hN] at hSrcBk; cases hSrcBk)).symm.trans hSrcBk) hBkD
  have hOrigPair : ∀ padInp, sf.inputs = [sinp, padInp] → sf.orig.inputs = [sinp.orig, padInp.orig] := fun padInp hInpsEq => by
    have hL := hSfP.inputs_len; rw [hInpsEq] at hL; rcases hO : sf.orig.inputs with _ | ⟨i0, _ | ⟨i1, _ | _⟩⟩ <;> try (simp [hO] at hL; done)
    simp [(hSfP.inputProps 0 sinp i0 (by simp [hInpsEq]) (by simp [hO])).orig_eq, (hSfP.inputProps 1 padInp i1 (by simp [hInpsEq]) (by simp [hO])).orig_eq]
  have hPadRootNe : ∀ pv, padSym? = some pv → ctx.al.forest.findRoot pv ≠ ctx.al.forest.findRoot o.buffer := fun pv hpv => by
    rw [hpv] at hPadSpec; obtain ⟨hIsPad, padInp, hInpsEq, rfl⟩ := hPadSpec; have hT := ctx.hal.trees_call_pad_disjoint sf.orig hfMem; rw [hk, hIsPad] at hT; exact (hT sinp.orig padInp.orig o (hOrigPair padInp hInpsEq) ho).1
  have hSrcRootOrAliasedPad : ctx.al.forest.findRoot sinp.orig.buffer ≠ ctx.al.forest.findRoot o.buffer ∨
      (isPadded = true ∧ ∃ cE pE trE, (cE, pE, trE) ∈ ctx.al.forest.parentOf ∧ trE.copyFunc = sf.orig.id ∧ trE.isPadded = true) := by
    have hT := ctx.hal.trees_call_pad_disjoint sf.orig hfMem; rw [hk] at hT
    cases isPadded with
    | false => exact Or.inl (hT o ho k sinp.orig (by rw [List.getElem?_eq_getElem hkO, hInpP.orig_eq]) (hNotElimEdge rfl k hkI))
    | true => cases padSym? with | none => simp at hPadSpec | some _ => obtain ⟨_, padInp, hInpsEq, _⟩ := hPadSpec; exact (hT sinp.orig padInp.orig o (hOrigPair padInp hInpsEq) ho).2.elim Or.inl (fun hE => Or.inr ⟨rfl, hE⟩)
  exact ⟨⟨k, hkI, hkO, hSfP, hInpP, hSinpMemOrig, bd, hfbd, hbdMem, hDimsNd, hInOutValid, hDstRootMut, hDstRootNotIn,
    hDstRankEq, hDstNb, hDstCM, hDstAlive, hDstBkAlloc, bs, srcBuf0, hfbs, (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbs,
    hLkSrc, hSrcRk, hSrcCM, hSrcCls, padBuf?, hPadInfo,
    by cases padSym? with | none => exact hPadInfo | some _ => obtain ⟨pb, h1, h2, h3, _⟩ := hPadInfo; exact ⟨pb, h1, h2, h3⟩,
    hBufDisjOfRootNe, hPadRootNe,
    fun dstId hDstBk pb hpb => by cases padSym? with | none => simp [hPadInfo] at hpb | some _ => obtain ⟨pb', _, hEqP, _, bp, hfbp, _, _, hPCls⟩ := hPadInfo; rw [hEqP, Option.some.injEq] at hpb; subst pb'; obtain ⟨_, padInp, _, rfl⟩ := hPadSpec; exact hBufDisjOfRootNe padInp.orig pb bp hfbp (hPadRootNe _ rfl) hPCls dstId hDstBk,
    hSrcRootOrAliasedPad,
    isPureExprList_pointBounds fun iv hiv => let ⟨e, hm, _, _⟩ := (hSfP.copyProps copyOp isPadded hk).point_bounds sinp hsinp iv hiv; ⟨e, hm, ((hInpP.bounds_safe iv hiv).1 e hm).1⟩⟩⟩

/-- Source reads in `curSt` match `st` when `curSt` is framed on `dstBuf0` (and `curSt = st` for padded copies). -/
theorem CopyEdgeSetup.readSrcSame {curSt : RuntimeState}
    (S : CopyEdgeSetup ctx r env live st sf copyOp isPadded o sinp padSym? dstBuf0)
    (hPaddedCurEq : isPadded = true → curSt = st) {dstId : AllocId} (hDstBk : dstBuf0.backing = .alloc dstId)
    (hSO : Heap.SameOutside (dstBuf0.allocId?.toList) st.heap curSt.heap) (hLen : curSt.heap.allocs.length = st.heap.allocs.length) (x : Coord) :
    curSt.heap.readBuf S.srcBuf0 x = st.heap.readBuf S.srcBuf0 x := by
  rcases S.hSrcRootOrAliasedPad with hNe | ⟨hP, _⟩
  · exact readBuf_eq_of_sameOutside_len (by simpa [BufferVal.allocId?, BufBacking.allocId?, hDstBk] using hSO) hLen (S.hBufDisjOfRootNe sinp.orig S.srcBuf0 S.bs S.hfbs hNe S.hSrcCls dstId hDstBk) x
  · rw [hPaddedCurEq hP]
end CopyEdgeSetupSec

end Slinky.Builder
