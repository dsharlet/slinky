/-
emitCopy, emitCall, and emitFunc soundness and completeness.
-/

module

public import Slinky.Builder.Soundness.CopyEdgeSound
public import Slinky.Builder.Soundness.CopyEdgeComplete

@[expose] public section

namespace Slinky.Builder

/-! ### Section 4b Part 2: `emitCopy` & `emitFunc` Soundness and Completeness -/

/-! #### Shared Private Abbreviations & Micro-Helpers -/

private abbrev SliceHit (fnEnv : PureExprEnv) (env : Env) (xs : List (Option Expr)) (c : Coord) : Bool :=
  (xs.zipIdx).all fun (sliceE?, d) => match sliceE? with
    | none => true | some e => match evalPureInt fnEnv env e with | .ok v => c.getD d 0 == v | .error _ => false
private abbrev CopyFrame (st curSt : RuntimeState) (dstBuf0 : BufferVal) : Prop :=
  curSt.sems = st.sems ∧ curSt.trace = st.trace ∧ curSt.nextTraceToken = st.nextTraceToken ∧
  curSt.heap.allocs.length = st.heap.allocs.length ∧ Heap.SameOutside (dstBuf0.allocId?.toList) st.heap curSt.heap ∧
  ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
    ∃ a_c, curSt.heap.get? dstId = some a_c ∧
      a_c.dims = a₀.dims ∧ a_c.elemSize = a₀.elemSize ∧ a_c.storage = a₀.storage ∧ a_c.alive = a₀.alive ∧
      ∀ key, ¬ CellInWrittenRegion [dstBuf0] dstId a₀.dims key → a_c.cells key = a₀.cells key
private abbrev CopyFold (fnEnv : PureExprEnv) (ρ : Env) (o : FuncOutput) (zs : List (FuncInput × MathBuf)) (c : Coord) : Option Val :=
  zs.foldl (fun acc (inp, mb) => match evalCopyInputAt fnEnv ρ o inp mb none c with | some v => some v | none => acc) none
private abbrev ExtCoverHit (ctx : SimCtx) (env : Env) (o : FuncOutput) (dstRank : Nat) (sinp : SanitizedFuncInput) (c : Coord) : Prop :=
  SliceHit ctx.opEnv.exprFns env sinp.outputSlice c = true ∧
  (match evalPureBox ctx.opEnv.exprFns env sinp.outputCrop with | .ok box => MathBuf.coordInOptBox box c | .error _ => false) = true ∧
  edgeInputCropImplied o dstRank sinp.toFuncInput = true

section PrivateHelpers
variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}

private theorem CopyFrame.refl (st : RuntimeState) (dstBuf0 : BufferVal) : CopyFrame st st dstBuf0 :=
  ⟨rfl, rfl, rfl, rfl, Heap.sameOutside_refl _ _, fun _ a₀ _ hg => ⟨a₀, hg, rfl, rfl, rfl, rfl, fun _ _ => rfl⟩⟩
private theorem optSlice_exprSafe {P : Var → Prop} : ∀ {xs : List (Option Expr)} {e : Expr},
    isPureExprOptList xs = true → exprHasNoBufFieldOptList xs = true → (∀ v, exprMentionsVarOptList v xs = true → P v) →
    some e ∈ xs → ExprSafe P e
  | [], _, _, _, _, h => by simp at h
  | none :: xs, _, hp, hn, hm, hmem => optSlice_exprSafe (xs := xs) hp hn hm ((List.mem_cons.mp hmem).resolve_left (by simp))
  | some _ :: xs, _, hp, hn, hm, hmem => by
    simp only [isPureExprOptList, exprHasNoBufFieldOptList, Bool.and_eq_true] at hp hn
    rcases List.mem_cons.mp hmem with h | h
    · cases h; exact ⟨hp.1, hn.1, fun v hv => hm v (by simp [exprMentionsVarOptList, hv])⟩
    · exact optSlice_exprSafe (xs := xs) hp.2 hn.2 (fun v hv => hm v (by simp [exprMentionsVarOptList, hv])) h
private theorem cropMatch_iff {fnEnv : PureExprEnv} {ρ : Env} {box : BoxExpr} {c : Coord} :
    (match evalPureBox fnEnv ρ box with | .ok b => MathBuf.coordInOptBox b c | .error _ => false) = true ↔
    ∃ eOC, evalPureBox fnEnv ρ box = .ok eOC ∧ MathBuf.CoordInOptBox eOC c := by
  cases evalPureBox fnEnv ρ box <;> simp [coordInOptBox_iff]
private theorem sliceHit_of_all_none {fnEnv : PureExprEnv} {xs : List (Option Expr)} {c : Coord}
    (h : xs.all Option.isNone = true) : SliceHit fnEnv env xs c = true :=
  List.all_eq_true.mpr fun ⟨s?, d⟩ hp => by
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp; rw [List.getElem_zipIdx] at hgk
    have hMem : s? ∈ xs := (Prod.mk.inj hgk).1 ▸ List.getElem_mem (by simpa using hk)
    cases s? with | none => rfl | some _ => have := List.all_eq_true.mp h _ hMem; simp at this
private theorem sliceHit_getElem? {fnEnv : PureExprEnv} {xs : List (Option Expr)} {c : Coord}
    (hAll : SliceHit fnEnv env xs c = true) {d : Nat} {e : Expr} (hde : xs[d]? = some (some e)) :
    evalPureInt fnEnv env e = .ok (c.getD d 0) := by
  obtain ⟨hd, hEq⟩ := List.getElem?_eq_some_iff.mp hde
  have hH := List.all_eq_true.mp hAll (some e, d) (List.mem_iff_getElem.mpr ⟨d, by simp [hd], by simp [hEq]⟩)
  cases hE : evalPureInt fnEnv env e <;> simp_all
private theorem pointBox_mapM_min_eq {fnEnv : PureExprEnv} {ρ : Env} : ∀ {bs : BoxExpr},
    (∀ iv ∈ bs, ∃ e, iv.min = some e) →
    (bs.map fun iv => iv.min.getD (.const 0)).mapM (evalPureInt fnEnv ρ) =
    bs.mapM (fun iv => match iv.min with | some e => evalPureInt fnEnv ρ e | none => .error .outOfBounds)
  | [], _ => rfl
  | iv :: _, hp => by
    obtain ⟨e, hm⟩ := hp iv List.mem_cons_self; simp only [List.map_cons, List.mapM_cons, hm, Option.getD_some, bind, Except.bind]
    cases evalPureInt fnEnv ρ e with | error _ => rfl | ok _ => simp [pointBox_mapM_min_eq fun x hx => hp x (List.mem_cons_of_mem _ hx)]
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
private theorem SimCtx.parentOf?_none_of_extOrConst (ctx : SimCtx) {v : Var}
    (h : v ∈ ctx.spec.inputs ∨ v ∈ ctx.spec.outputs ∨ ∃ b, ctx.spec.findBuffer? v = some b ∧ b.constant.isSome = true) :
    ctx.al.forest.parentOf? v = none := by
  cases hP : ctx.al.forest.parentOf? v with | none => rfl | some pr =>
  exfalso; obtain ⟨ch, _, _, _, _, hCF, _, _, _, _, ep⟩ := (ctx.hal.edges_valid v pr.1 pr.2 ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hP)).unpack
  have hB := findNode?_basic ctx.hf hCF
  rcases h with hI | hO | ⟨b, hfb, hC⟩
  · exact absurd (hB.isInput_eq.symm.trans ep.child_notInput) (by simp [hI])
  · exact absurd (hB.isOutput_eq.symm.trans ep.child_notOutput) (by simp [hO])
  · have hbM := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfb
    exact absurd (((ctx.ha.nodeValid hbM.1 (hbM.2 ▸ hCF)).expr_eq ▸ hB.isConstant_eq).symm.trans ep.child_notConst) (by simp [hC])
private theorem SimCtx.copyOut_internal (ctx : SimCtx) {f : Func} (hfMem : f ∈ ctx.spec.funcs)
    {o : FuncOutput} (ho : f.outputs = [o]) {bd : BufferExpr} (hfbd : ctx.spec.findBuffer? o.buffer = some bd)
    (hNotExt : o.buffer ∉ ctx.spec.outputs) : IsInternalBuf ctx.spec bd ∧ ctx.spec.findProducer? o.buffer = some f := by
  have hv := ctx.ha.resolved_valid; have hbdM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbd
  have hProd : ctx.spec.findProducer? o.buffer = some f := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, by simp [ho], rfl⟩
  refine ⟨⟨hbdM.1, fun hin => let ⟨_, _, _, hNP⟩ := hv.inputs_valid bd.sym hin; hNP f hfMem o (by simp [ho]) hbdM.2.symm, hbdM.2.symm ▸ hNotExt, ?_, by simp [hbdM.2, hProd]⟩, hProd⟩
  cases hcb : bd.constant with | none => rfl | some _ => exact absurd hbdM.2.symm ((hv.buffers_disjoint_args_lets bd hbdM.1).2.2 (by simp [hcb]) f hfMem o (by simp [ho]))
private theorem SimCtx.copyOut_mut (ctx : SimCtx) {f : Func} (hfMem : f ∈ ctx.spec.funcs)
    {o : FuncOutput} (ho : f.outputs = [o]) {bd : BufferExpr} (hfbd : ctx.spec.findBuffer? o.buffer = some bd)
    (hNotElim : ctx.al.isEliminatedProducer o.buffer = false) : IsMutableRoot ctx o.buffer := by
  by_cases hExt : o.buffer ∈ ctx.spec.outputs
  · exact ctx.isMutableRoot_of_extOut hExt
  · have hbdM := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfbd
    exact hbdM.2 ▸ ctx.root_mutable_of_not_elim (ctx.copyOut_internal hfMem ho hfbd hExt).1 (hbdM.2.symm ▸ hNotElim)
private theorem eliminatedEdge_unpack {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {idx : Nat} {sinp : SanitizedFuncInput} (hSinpAt : sf.inputs[idx]? = some sinp)
    (hElim : ctx.al.forest.isEliminatedEdge sf.orig.id idx = true) :
    ∃ cE pE trE chE paE oE,
      (cE, pE, trE) ∈ ctx.al.forest.parentOf ∧ trE.copyFunc = sf.orig.id ∧ trE.inputIdx = idx ∧ trE.isPadded = false ∧
      ctx.ap.findNode? cE = some chE ∧ ctx.ap.findNode? pE = some paE ∧ sf.orig.outputs = [oE] ∧
      AliasEdgeProps ctx.spec ctx.fp ctx.al.forest cE pE trE chE paE sf sinp oE := by
  have hMem : (sf.orig.id, idx) ∈ ctx.al.forest.eliminatedEdges := by
    obtain ⟨⟨_, _⟩, hp, hEq⟩ := List.any_eq_true.mp hElim; simp_bool at hEq; exact hEq.1 ▸ hEq.2 ▸ hp
  obtain ⟨cE, pE, trE, hMemE, hCopyIdE, hIdxE, hPadE⟩ := ctx.hal.eliminated_valid sf.orig.id idx hMem
  obtain ⟨chE, paE, sfE, sinpE, oE, hChF, hPaF, hSfF, hOutsE, hSinpAtE, epE⟩ := (ctx.hal.edges_valid cE pE trE hMemE).unpack
  have := findSanFunc?_eq_of_mem ctx.ha hsf (hCopyIdE ▸ hSfF); subst sfE; rw [hIdxE, hSinpAt, Option.some.injEq] at hSinpAtE; subst sinpE
  exact ⟨cE, pE, trE, chE, paE, oE, hMemE, hCopyIdE, hIdxE, hPadE, hChF, hPaF, hOutsE, epE⟩
private theorem live_root_spec {b : BufferExpr} {info : LiveBufInfo}
    (hLP : LiveBufValid ctx r env live done st b info) (hMut : IsMutableRoot ctx b.sym) :
    (∃ ri, live info.rootSym = some ri ∧ info.rootBuf = ri.sharedBuf ∧ info.rootBacking = ri.rootBacking) ∨
    (∃ (j : Nat) (ob : BufferVal), ctx.spec.outputs[j]? = some info.rootSym ∧ ctx.outBufs[j]? = some ob ∧ info.rootBuf = ob ∧ info.rootBacking = ob.backing) := by
  cases hLP.hRoot with
  | internal _ ri _ h => exact Or.inl ⟨ri, h.live_root, h.rootBuf_eq, h.rootBacking_eq.trans h.rInfo_rootBacking_eq.symm⟩
  | extOut j ob h => exact Or.inr ⟨j, ob, h.output_at, h.outBuf_at, h.rootBuf_eq, h.rootBacking_eq⟩
  | extIn _ _ h => exact absurd (hLP.hRootSym ▸ List.mem_of_getElem? h.input_at) hMut.1
  | constBuf rb _ h => have := hMut.2 rb (hLP.hRootSym ▸ h.findBuffer); simp [h.constant_eq] at this
private theorem live_not_extOut (hInv : SimInv ctx r env live done st) {s : Var} {ri : LiveBufInfo} {j : Nat}
    (hL : live s = some ri) (hj : ctx.spec.outputs[j]? = some s) : False :=
  let ⟨_, hfb, hInt, _⟩ := hInv.hLiveSound s ri hL
  hInt.notOutput ((findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfb |>.2 ▸ List.mem_of_getElem? hj)
private theorem live_rootBuf_backing_eq (hInv : SimInv ctx r env live done st) {b1 b2 : BufferExpr} {i1 i2 : LiveBufInfo}
    (hLP1 : LiveBufValid ctx r env live done st b1 i1) (hLP2 : LiveBufValid ctx r env live done st b2 i2)
    (hSym : i1.rootSym = i2.rootSym) (hMut1 : IsMutableRoot ctx b1.sym) (hMut2 : IsMutableRoot ctx b2.sym) :
    i1.rootBuf = i2.rootBuf ∧ i1.rootBacking = i2.rootBacking := by
  rcases live_root_spec hLP1 hMut1 with ⟨r1, hL1, hB1, hK1⟩ | ⟨j1, o1, hj1, ho1, hB1, hK1⟩ <;>
    rcases live_root_spec hLP2 hMut2 with ⟨r2, hL2, hB2, hK2⟩ | ⟨j2, o2, hj2, ho2, hB2, hK2⟩
  · rw [hSym, hL2, Option.some.injEq] at hL1; subst r2; exact ⟨hB1.trans hB2.symm, hK1.trans hK2.symm⟩
  · exact absurd (hSym ▸ hj2) (live_not_extOut hInv hL1)
  · exact absurd hj1 (live_not_extOut hInv (hSym ▸ hL2))
  · have hjEq := nodup_getElem?_inj (List.nodup_append.mp ctx.ha.resolved_valid.ext_nodup).2.1 (hSym ▸ hj1) hj2; subst hjEq
    rw [ho1, Option.some.injEq] at ho2; subst ho2; exact ⟨hB1.trans hB2.symm, hK1.trans hK2.symm⟩
private theorem live_rootBuf_backing_eq_extOut (hInv : SimInv ctx r env live done st) {b : BufferExpr} {info : LiveBufInfo}
    (hLP : LiveBufValid ctx r env live done st b info) (hMut : IsMutableRoot ctx b.sym)
    {sym : Var} {j : Nat} {ob0 : BufferVal} (hSym : info.rootSym = sym) (hj : ctx.spec.outputs[j]? = some sym) (hob0 : ctx.outBufs[j]? = some ob0) :
    info.rootBuf = ob0 ∧ info.rootBacking = ob0.backing := by
  rcases live_root_spec hLP hMut with ⟨_, hL, _⟩ | ⟨j2, ob2, hj2, hob2, hB, hK⟩
  · exact absurd (hSym.symm ▸ hj) (live_not_extOut hInv hL)
  · have hjEq := nodup_getElem?_inj (List.nodup_append.mp ctx.ha.resolved_valid.ext_nodup).2.1 (hSym ▸ hj2) hj; subst hjEq
    rw [hob0, Option.some.injEq] at hob2; subst hob2; exact ⟨hB, hK⟩
private theorem live_readBuf_eq_of_toRoot (hInv : SimInv ctx r env live done st) {b1 b2 : BufferExpr} {i1 i2 : LiveBufInfo} {c1 c2 : Coord}
    (hLP1 : LiveBufValid ctx r env live done st b1 i1) (hLP2 : LiveBufValid ctx r env live done st b2 i2)
    (hSym : i1.rootSym = i2.rootSym) (hMut1 : IsMutableRoot ctx b1.sym) (hMut2 : IsMutableRoot ctx b2.sym)
    (hc1 : i1.curBuf.ContainsCoord c1) (hc2 : i2.fullBuf.ContainsCoord c2) (hToR : i1.toRoot c1 = i2.toRoot c2) :
    st.heap.readBuf i1.curBuf c1 = st.heap.readBuf i2.fullBuf c2 := by
  have hR := live_rootBuf_backing_eq hInv hLP1 hLP2 hSym hMut1 hMut2
  obtain ⟨hBkC, hcF1, hMapC⟩ := hLP1.hCurToFull c1 hc1; obtain ⟨_, _, hMapF1⟩ := hLP1.hFullToRoot c1 hcF1; obtain ⟨hBkF2, _, hMapF2⟩ := hLP2.hFullToRoot c2 hc2
  unfold Heap.readBuf; rw [(containsCoord_iff _ _).mpr hc1, (containsCoord_iff _ _).mpr hc2, hBkC.trans (hR.2.trans hBkF2.symm), hMapC, hMapF1, hMapF2, hR.1, hToR]
private theorem LiveBufValid.root_has_buf {b : BufferExpr} {info : LiveBufInfo}
    (hLP : LiveBufValid ctx r env live done st b info) : ∃ rb, ctx.spec.findBuffer? info.rootSym = some rb := by
  cases hLP.hRoot with
  | internal rb _ _ hR | constBuf rb _ hR => exact ⟨rb, hR.findBuffer⟩
  | extOut _ _ hR => exact let ⟨rb, h, _⟩ := ctx.ha.resolved_valid.outputs_valid _ (List.mem_of_getElem? hR.output_at); ⟨rb, h⟩
  | extIn _ _ hR => exact let ⟨rb, h, _⟩ := ctx.ha.resolved_valid.inputs_valid _ (List.mem_of_getElem? hR.input_at); ⟨rb, h⟩
private theorem SimCtx.mutRootNode (ctx : SimCtx) {v : Var} (hMut : IsMutableRoot ctx v)
    (hHasBuf : ∃ rb, ctx.spec.findBuffer? (ctx.al.forest.findRoot v) = some rb) :
    ∃ rn, ctx.ap.findNode? (ctx.al.forest.findRoot v) = some rn ∧ rn.isInput = false ∧ rn.isConstant = false := by
  obtain ⟨rb, hfrb⟩ := hHasBuf; have hrbM := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfrb
  obtain ⟨rn, hRnF, hRnV⟩ := ctx.ha.nodes_complete rb hrbM.1
  refine ⟨rn, hrbM.2 ▸ hRnF, hRnV.isInput_eq.trans (decide_eq_false (hrbM.2.symm ▸ hMut.1)), ?_⟩
  rw [hRnV.isConstant_eq]; have := hMut.2 rb hfrb; cases hcb : rb.constant <;> simp_all
private theorem hasAnyFold_of_dimFoldAt {fp : FoldedPipeline} {s : Var} {d : Nat} {fi : DimFoldInfo}
    (h : fp.dimFoldAt s d = some fi) : hasAnyFold fp s = true := by
  unfold hasAnyFold FoldedPipeline.dimFoldAt at *
  cases hbf : fp.findBufFold? s with | none => simp [hbf] at h | some bf =>
  simp only [hbf] at h ⊢; cases h0 : bf.foldFactors[d]? with
  | none => simp [h0] at h | some x => cases x with | none => simp [h0] at h | some _ => exact List.any_eq_true.mpr ⟨_, List.mem_of_getElem? h0, rfl⟩
private theorem copyFold_foldl_none {fnEnv : PureExprEnv} {ρ : Env} {o : FuncOutput} {c : Coord} :
    ∀ {zs : List (FuncInput × MathBuf)} {acc : Option Val}, (∀ p ∈ zs, evalCopyInputAt fnEnv ρ o p.1 p.2 none c = none) →
      zs.foldl (fun a (inp, mb) => match evalCopyInputAt fnEnv ρ o inp mb none c with | some v => some v | none => a) acc = acc
  | [], _, _ => rfl
  | p :: _, _, h => by simp [List.foldl_cons, h p List.mem_cons_self, copyFold_foldl_none fun q hq => h q (List.mem_cons_of_mem _ hq)]
private theorem copyFold_eq_at_idx {fnEnv : PureExprEnv} {ρ : Env} {o : FuncOutput}
    {zs : List (FuncInput × MathBuf)} {c : Coord} {idx : Nat} {inp : FuncInput} {mb : MathBuf} (hAt : zs[idx]? = some (inp, mb))
    (hOther : ∀ j p, j ≠ idx → zs[j]? = some p → evalCopyInputAt fnEnv ρ o p.1 p.2 none c = none) :
    CopyFold fnEnv ρ o zs c = evalCopyInputAt fnEnv ρ o inp mb none c := by
  obtain ⟨hLt, hEq⟩ := List.getElem?_eq_some_iff.mp hAt; unfold CopyFold
  conv_lhs => rw [← List.take_append_drop idx zs, List.drop_eq_getElem_cons hLt, hEq]
  rw [List.foldl_append, copyFold_foldl_none (zs := zs.take idx) fun p hp => by obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp; simp at hk; exact hOther k p (by omega) (by rw [List.getElem?_eq_getElem (by omega), ← hgk, List.getElem_take]),
    List.foldl_cons, copyFold_foldl_none (zs := zs.drop (idx + 1)) fun p hp => by obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp; simp at hk; exact hOther (idx + 1 + k) p (by omega) (by rw [List.getElem?_eq_getElem (by omega), ← hgk, List.getElem_drop])]
  dsimp only; cases evalCopyInputAt fnEnv ρ o inp mb none c <;> rfl
end PrivateHelpers

/-! #### `lookupCopyDst` & `afterCopyUpdate` -/

/-- Helper: look up the destination buffer view and its `SimInv` domain/classification
    for any single-output copy `SanitizedFunc` computed at scope `r` with mutable root. -/
theorem SimInv.lookupCopyDst {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hMutO : IsMutableRoot ctx o.buffer) :
    ∃ (dstBuf0 : BufferVal) (obR : BoxExpr) (eobR : List (Option Int × Option Int)),
      env.lookupBuf o.buffer = some dstBuf0 ∧
      ctx.fp.curBoundsAt r o.buffer = some obR ∧
      evalPureBox ctx.opEnv.exprFns env obR = .ok eobR ∧
      (∀ c : Coord, dstBuf0.ContainsCoord c ↔ MathBuf.CoordInOptBox eobR c) ∧
      ((∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some o.buffer ∧ ctx.outBufs[j]? = some ob0 ∧
          dstBuf0.rank = ob0.rank ∧
          (dstBuf0.backing = ob0.backing ∨ dstBuf0.backing = .none) ∧
          (∀ c, dstBuf0.ContainsCoord c → dstBuf0.backing = ob0.backing ∧ ob0.ContainsCoord c ∧ dstBuf0.toAllocCoord c = ob0.toAllocCoord c) ∧
          NonBroadcast dstBuf0 ∧ CoordMapInRange dstBuf0 ∧
          (∀ id a, ob0.backing = .alloc id → ctx.st₀.heap.get? id = some a → InjectiveStorage dstBuf0 a.dims)) ∨
        (∃ b info, ctx.spec.findBuffer? o.buffer = some b ∧ IsInternalBuf ctx.spec b ∧
          live b.sym = some info ∧ dstBuf0 = info.curBuf)) := by
  have hv := ctx.ha.resolved_valid; have hfMem := (ctx.ha.sanFuncs_props sf hsf).orig_mem
  obtain ⟨bd, hfbd, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
  have hbdM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbd
  have hProd : ctx.spec.findProducer? o.buffer = some sf.orig := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, by simp [ho], rfl⟩
  by_cases hExt : o.buffer ∈ ctx.spec.outputs
  · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hExt; have hjB : j < ctx.outBufs.length := by have := ctx.outBufs_len; omega
    obtain ⟨curOb, hEO⟩ := hInv.hExtOut j o.buffer ctx.outBufs[j] (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)
    obtain ⟨obR, eobR, hObR, hEvObR, hIff⟩ := hEO.curDom ⟨sf.orig, hProd, by rw [hComp]; exact LoopNest.Ancestor.refl r⟩
    exact ⟨curOb, obR, eobR, hEO.env_lookup, hObR, hEvObR, hIff,
      Or.inl ⟨j, ctx.outBufs[j], by rw [List.getElem?_eq_getElem hj, hgj], List.getElem?_eq_getElem hjB, hEO.rank_eq, hEO.backing_ok, hEO.toBase, hEO.nonBroadcast, hEO.coordMapInRange, hEO.injective⟩⟩
  · have ⟨hInt, _⟩ := ctx.copyOut_internal hfMem ho hfbd hExt
    have hLvSome := hLiveComp bd hInt (by rw [← hComp]; exact LoopNest.Ancestor.trans (hv.storeAt_internal_valid bd hInt.mem hInt.notInput hInt.notOutput hInt.notConst sf.orig (hbdM.2.symm ▸ hProd)).2.1 (hv.func_scopes_valid sf.orig hfMem).2.2)
    cases hLv : live bd.sym with | none => simp [hLv] at hLvSome | some info =>
    have hLP := hInv.hLiveProps bd info (hbdM.2 ▸ hfbd) hLv
    obtain ⟨obR, eobR, hObR, hEvObR, hIff, _⟩ := hLP.hCurDom ⟨sf.orig, hbdM.2.symm ▸ hProd, by rw [hComp]; exact LoopNest.Ancestor.refl r⟩
      (by rw [hLP.hRootSym, hbdM.2]; exact hMutO.1) (by rw [hLP.hRootSym, hbdM.2]; exact hMutO.2)
    exact ⟨info.curBuf, obR, eobR, hbdM.2 ▸ hLP.hEnvCur, hbdM.2 ▸ hObR, hEvObR, hIff, Or.inr ⟨bd, info, hfbd, hInt, hLv, rfl⟩⟩

/-- Post-copy `SimInv` + `FuncPostDone` update (delegates to unified `SimInv.afterWrite`!). -/
theorem SimInv.afterCopyUpdate {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st st' : RuntimeState} (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hNotElimO : ctx.al.isEliminatedProducer o.buffer = false)
    {dstBuf0 : BufferVal} {obR : BoxExpr} {eobR : List (Option Int × Option Int)}
    (hLkDst : env.lookupBuf o.buffer = some dstBuf0)
    (hObR : ctx.fp.curBoundsAt r o.buffer = some obR)
    (hEvObR : evalPureBox ctx.opEnv.exprFns env obR = .ok eobR)
    (hDstDom : ∀ c : Coord, dstBuf0.ContainsCoord c ↔ MathBuf.CoordInOptBox eobR c)
    (hStateEq : st'.sems = st.sems ∧ st'.trace = st.trace ∧ st'.nextTraceToken = st.nextTraceToken)
    (hFrameSt :
      st'.heap.allocs.length = st.heap.allocs.length ∧
      Heap.SameOutside (dstBuf0.allocId?.toList) st.heap st'.heap ∧
      ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
        ∃ a₁, st'.heap.get? dstId = some a₁ ∧
          a₁.dims = a₀.dims ∧ a₁.elemSize = a₀.elemSize ∧ a₁.storage = a₀.storage ∧ a₁.alive = a₀.alive ∧
          ∀ key, ¬ CellInWrittenRegion [dstBuf0] dstId a₀.dims key → a₁.cells key = a₀.cells key)
    (hOutMatch : ∀ outMB : MathBuf, ctx.valMap o.buffer = some outMB →
      ∀ c : Coord, dstBuf0.ContainsCoord c → st'.heap.readBuf dstBuf0 c = outMB.data c) :
    ∃ done' : DonePred,
      SimInv ctx r env live done' st' ∧
      FuncPostDone ctx r live env sf.orig done done' ∧
      st.heap.allocs.length ≤ st'.heap.allocs.length := by
  have hStEq : st' = { st with heap := st'.heap } := by cases st; cases st'; rcases hStateEq with ⟨rfl, rfl, rfl⟩; rfl
  obtain ⟨done', hInv', hPost'⟩ := hInv.afterWrite hLiveComp hsf hComp (fun o' ho' => by rw [ho, List.mem_singleton] at ho'; exact ho' ▸ hNotElimO)
    (outBoxesR := [obR]) (eOutBoxesR := [eobR]) (outBufs := [dstBuf0])
    (by simp [ho, hObR, bind, Option.bind, pure]) (by simp [ho]) rfl (by simp [ho, lookupBuffers, hLkDst, bind, Except.bind, pure, Except.pure]) (by simp [ho])
    (fun k ob eob h1 h2 => by cases k with | zero => simp at h1 h2; subst ob; subst eob; exact hEvObR | succ _ => simp at h1)
    (fun k o' curB eob h1 h2 h3 => by cases k with | zero => simp [ho] at h1 h2 h3; subst o'; subst curB; subst eob; exact hDstDom | succ _ => simp at h2)
    { allocs_le := by omega, sameOutside := (by cases h : dstBuf0.allocId? <;> simp [h] : [dstBuf0].filterMap BufferVal.allocId? = dstBuf0.allocId?.toList) ▸ hFrameSt.2.1,
      alloc_upd := fun ob id a hob hbk hg => by simp only [List.mem_singleton] at hob; subst ob; exact hFrameSt.2.2 id a hbk hg }
    (fun k o' curB outMB h1 h2 hmb c hc => by cases k with | zero => simp [ho] at h1 h2; subst h1; subst h2; exact hOutMatch outMB hmb c hc | succ _ => simp at h2)
  exact ⟨done', hStEq.symm ▸ hInv', hPost', by omega⟩

/-! #### Pure Box, Coverage, Preimage, and Copy-Input Helpers -/

/-- Helper: evaluate a single-dim cropped `BoxExpr` (all other dims unconstrained) when the cropped
    dim `[lo, hi]` evaluates to `[vLo, vHi]` containing `c.getD d 0`. -/
theorem evalPureBox_singleCrop_contains {fnEnv : PureExprEnv} {ρ : Env} {c : Coord} :
    ∀ (offset d : Nat) (crop : BoxExpr) (vLo vHi : Int),
      (∀ k iv, crop[k]? = some iv → offset + k ≠ d → isUnconstrainedInterval iv = true) →
      (∀ k iv, crop[k]? = some iv → offset + k = d →
        evalPureInterval fnEnv ρ iv = .ok (some vLo, some vHi) ∧ vLo ≤ c.getD d 0 ∧ c.getD d 0 ≤ vHi) →
      ∃ eBox : List (Option Int × Option Int),
        evalPureBox fnEnv ρ crop = .ok eBox ∧
        ∀ (k : Nat) (lo? hi? : Option Int), eBox[k]? = some (lo?, hi?) →
          (∀ lo, lo? = some lo → lo ≤ c.getD (offset + k) 0) ∧
          (∀ hi, hi? = some hi → c.getD (offset + k) 0 ≤ hi) := fun offset d crop vLo vHi hUnc hAtD => by
  refine ⟨crop.zipIdx.map fun (_, k) => if offset + k == d then (some vLo, some vHi) else (none, none), ?_, fun k lo? hi? hk => ?_⟩
  · rw [evalPureBox_eq_ok_iff]; refine ⟨by simp, fun k iv eiv h1 h2 => ?_⟩
    rw [List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem (List.getElem?_eq_some_iff.mp h1).1] at h2
    simp only [Option.map_some, Nat.zero_add, Option.some.injEq] at h2; subst eiv
    by_cases hEq : offset + k = d
    · simpa [hEq] using (hAtD k iv h1 hEq).1
    · have hU := hUnc k iv h1 hEq; simp only [isUnconstrainedInterval, Bool.and_eq_true, Option.isNone_iff_eq_none] at hU; simp [beq_false_of_ne hEq, evalPureInterval, hU.1, hU.2, bind, Except.bind]
  · have hkLt : k < crop.length := by have := (List.getElem?_eq_some_iff.mp hk).1; simpa using this
    rw [List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hkLt] at hk; simp only [Option.map_some, Nat.zero_add, Option.some.injEq] at hk
    by_cases hEq : offset + k = d
    · simp only [hEq, beq_self_eq_true, ↓reduceIte, Prod.mk.injEq] at hk; rcases hk with ⟨rfl, rfl⟩
      have h := hAtD k crop[k] (List.getElem?_eq_getElem hkLt) hEq; exact ⟨fun _ he => by cases he; rw [hEq]; exact h.2.1, fun _ he => by cases he; rw [hEq]; exact h.2.2⟩
    · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte, Prod.mk.injEq] at hk; rcases hk with ⟨rfl, rfl⟩; simp

/-- For an unpadded external-output copy, `RootChecksOk` + `classifyExtOutputCopy_spec`
    guarantee that every coordinate `c` in `ob0` is covered by some sanitized input edge `sinp ∈ sf.inputs`
    satisfying slice, outputCrop, and `edgeInputCropImplied` at `env`. -/
theorem classifyExtOutputCopy_cover_edge {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} (hk : sf.orig.kind = .copy copyOp false)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    {j : Nat} {ob0 : BufferVal}
    (hj : ctx.spec.outputs[j]? = some o.buffer) (hob0 : ctx.outBufs[j]? = some ob0)
    {c : Coord} (hcOb0 : ob0.ContainsCoord c) :
    ∃ sinp ∈ sf.inputs,
      ((sinp.outputSlice.zipIdx).all fun (sliceE?, d) =>
        match sliceE? with
        | none => true
        | some e => match evalPureInt ctx.opEnv.exprFns env e with | .ok v => c.getD d 0 == v | .error _ => false) = true ∧
      (match evalPureBox ctx.opEnv.exprFns env sinp.outputCrop with
       | .ok box => MathBuf.coordInOptBox box c
       | .error _ => false) = true ∧
      edgeInputCropImplied o ob0.rank sinp.toFuncInput = true := by
  have hv := ctx.ha.resolved_valid; have hSfP := ctx.ha.sanFuncs_props sf hsf; have hfMem := hSfP.orig_mem
  have hExtO : o.buffer ∈ ctx.spec.outputs := List.mem_of_getElem? hj
  obtain ⟨bd, hfbd, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
  have hbdM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbd
  have hOb0Rk := ctx.hOutRank j o.buffer bd ob0 hj hfbd hob0; have hOb0Nb := ctx.outBuf_nonBroadcast ob0 (List.mem_of_getElem? hob0)
  have hOb0NE : ob0.isEmpty = false := by cases hE : ob0.isEmpty with | false => rfl | true => exact absurd hcOb0 ((isEmpty_iff_no_coord hOb0Nb).mp hE c)
  obtain ⟨_, cov, hCovEq, hCls⟩ := (hSfP.copyProps copyOp false hk).unpadded_extOut rfl o bd ho hExtO hfbd
  have hProp := classifyExtOutputCopy_spec hCls
  have hBdNotIn : bd.sym ∉ ctx.spec.inputs := fun hin => let ⟨_, _, _, hNP⟩ := hv.inputs_valid bd.sym hin; hNP sf.orig hfMem o (by simp [ho]) hbdM.2.symm
  obtain ⟨obRoot, hObRoot, hLenRoot, _, hBndRoot⟩ := ctx.ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) bd hbdM.1
  have hDimInfo : ∀ d < bd.dims.length, (∃ L R, obRoot[d]? = some ⟨some L, some R⟩) ∧ (ob0.dim d).min ≤ c.getD d 0 ∧ c.getD d 0 ≤ (ob0.dim d).max := fun d hd => by
    have hdR : d < obRoot.length := by omega
    have hB := List.all_eq_true.mp (hBndRoot hBdNotIn) obRoot[d] (List.getElem_mem hdR)
    simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hB; obtain ⟨⟨L, hL⟩, ⟨R, hR⟩⟩ := hB
    have hdO : d < ob0.dims.length := by unfold BufferVal.rank at hOb0Rk; omega
    exact ⟨⟨L, R, by rw [List.getElem?_eq_getElem hdR]; cases hIv : obRoot[d]; simp_all⟩,
      by simpa [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdO] using (hcOb0 d ob0.dims[d] (List.getElem?_eq_getElem hdO)).resolve_left (hOb0Nb _ (List.getElem_mem hdO))⟩
  cases cov with
  | direct =>
    obtain ⟨inp0, hMapEq, hOCUnc, hSlNone, hICUnc⟩ := hProp
    rcases hInps : sf.inputs with _ | ⟨sinp, _ | _⟩ <;> try (simp [hInps] at hMapEq; done)
    simp only [hInps, List.map_cons, List.map_nil, List.cons.injEq, and_true] at hMapEq; subst inp0
    obtain ⟨eOC, hEvOC, hAllOC⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := env) hOCUnc
    dsimp only [SanitizedFuncInput.toFuncInput] at hEvOC hSlNone
    exact ⟨sinp, by simp, sliceHit_of_all_none hSlNone, by rw [hEvOC]; exact (coordInOptBox_iff eOC c).mpr (hAllOC c), by simp [edgeInputCropImplied, hICUnc]⟩
  | stackDim d sliceExprs =>
    obtain ⟨hdLt, hMapLen, hAllSt⟩ := hProp; obtain ⟨⟨L, R, hRootD⟩, hCD1, hCD2⟩ := hDimInfo d hdLt
    obtain ⟨vals, hValsLen, hValsEv, hValsCov⟩ := ctx.hChecks.extCopy_stack sf hsf copyOp o d sliceExprs hk ho (ctx.ha.spec_eq.symm ▸ hExtO) hCovEq obRoot L R (hbdM.2 ▸ hObRoot) hRootD j ob0 (ctx.ha.spec_eq.symm ▸ hj) hob0 hOb0NE
    obtain ⟨i, hiV, hgiV⟩ := List.getElem_of_mem (hValsCov (c.getD d 0) hCD1 hCD2)
    have ⟨hiS, hiE, hiO⟩ : i < sf.inputs.length ∧ i < sliceExprs.length ∧ i < sf.orig.inputs.length := by simp at hMapLen; have := hSfP.inputs_len; omega
    let sinp := sf.inputs[i]
    obtain ⟨hOCUnc, hICUnc, hExSl⟩ := hAllSt i sinp.toFuncInput sliceExprs[i] (by rw [List.getElem?_map, List.getElem?_eq_getElem hiS]; rfl) (List.getElem?_eq_getElem hiE)
    obtain ⟨_, hSlD, hSlOther⟩ := extractSingleSlice_spec hExSl; dsimp only [SanitizedFuncInput.toFuncInput] at hSlD hSlOther
    have hSlSafe := (hSfP.inputProps i sinp sf.orig.inputs[i] (List.getElem?_eq_getElem hiS) (List.getElem?_eq_getElem hiO)).outputSlice_safe
    have hEvEnvE : evalPureInt ctx.opEnv.exprFns env sliceExprs[i] = .ok (c.getD d 0) :=
      (evalPureInt_agreeOn_scope (optSlice_exprSafe hSlSafe.1 hSlSafe.2.1 hSlSafe.2.2 (List.mem_of_getElem? hSlD)) hInv.hAg0).trans (hValsEv i sliceExprs[i] (c.getD d 0) (List.getElem?_eq_getElem hiE) (by rw [List.getElem?_eq_getElem hiV, hgiV]))
    obtain ⟨eOC, hEvOC, hAllOC⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := env) hOCUnc; dsimp only [SanitizedFuncInput.toFuncInput] at hEvOC
    refine ⟨sinp, List.getElem_mem hiS, List.all_eq_true.mpr fun ⟨s?, idx'⟩ hp => ?_, by rw [hEvOC]; exact (coordInOptBox_iff eOC c).mpr (hAllOC c), by simp [edgeInputCropImplied, hICUnc]⟩
    obtain ⟨idx, hidx, hgp⟩ := List.getElem_of_mem hp; rw [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at hgp; rcases hgp with ⟨hsEq, rfl⟩
    have hAt : sinp.outputSlice[idx]? = some s? := by rw [List.getElem?_eq_getElem (by simpa using hidx), hsEq]
    by_cases hEq : idx = d
    · subst hEq; rw [hSlD, Option.some.injEq] at hAt; simp [← hAt, hEvEnvE]
    · rw [hSlOther idx s? hAt hEq]
  | concatDim d ranges =>
    obtain ⟨hdLt, hMapLen, vd, hVd, hAllCc⟩ := hProp; obtain ⟨⟨L, R, hRootD⟩, hCD1, hCD2⟩ := hDimInfo d hdLt
    obtain ⟨evalRanges, hRLen, hREv, hRCov⟩ := ctx.hChecks.extCopy_concat sf hsf copyOp o d ranges hk ho (ctx.ha.spec_eq.symm ▸ hExtO) hCovEq obRoot L R (hbdM.2 ▸ hObRoot) hRootD j ob0 (ctx.ha.spec_eq.symm ▸ hj) hob0 hOb0NE
    obtain ⟨q, hqMem, hqLo, hqHi⟩ := hRCov (c.getD d 0) hCD1 hCD2; obtain ⟨i, hiQ, hgiQ⟩ := List.getElem_of_mem hqMem
    have ⟨hiS, hiR, hiO⟩ : i < sf.inputs.length ∧ i < ranges.length ∧ i < sf.orig.inputs.length := by simp at hMapLen; have := hSfP.inputs_len; omega
    let sinp := sf.inputs[i]
    obtain ⟨hSlNone, hExCr, hCcImp⟩ := hAllCc i sinp.toFuncInput ranges[i] (by rw [List.getElem?_map, List.getElem?_eq_getElem hiS]; rfl) (List.getElem?_eq_getElem hiR)
    obtain ⟨_, hCrD, hCrOther⟩ := extractSingleCrop_spec hExCr; dsimp only [SanitizedFuncInput.toFuncInput] at hCrD hCrOther
    obtain ⟨hEvSanLo, hEvSanHi⟩ := hREv i ranges[i] q (List.getElem?_eq_getElem hiR) (by rw [List.getElem?_eq_getElem hiQ, hgiQ])
    have hSafeD := (hSfP.inputProps i sinp sf.orig.inputs[i] (List.getElem?_eq_getElem hiS) (List.getElem?_eq_getElem hiO)).outputCrop_safe ⟨some ranges[i].1, some ranges[i].2⟩ (List.mem_of_getElem? hCrD)
    obtain ⟨eOC, hEvOC, hInOC⟩ := evalPureBox_singleCrop_contains (fnEnv := ctx.opEnv.exprFns) (ρ := env) (c := c) 0 d sinp.outputCrop q.1 q.2 (fun k iv hk' hne => hCrOther k iv hk' (by omega)) fun k iv hk' heq => by
      have hkd : k = d := by omega
      subst hkd; rw [hCrD, Option.some.injEq] at hk'; subst iv
      exact ⟨by simp [evalPureInterval, (evalPureInt_agreeOn_scope (hSafeD.1 _ rfl) hInv.hAg0).trans hEvSanLo, (evalPureInt_agreeOn_scope (hSafeD.2 _ rfl) hInv.hAg0).trans hEvSanHi, bind, Except.bind, Except.map], hqLo, hqHi⟩
    refine ⟨sinp, List.getElem_mem hiS, sliceHit_of_all_none hSlNone, by rw [hEvOC]; exact (coordInOptBox_iff eOC c).mpr fun k lo? hi? hk' => by simpa using hInOC k lo? hi? hk', ?_⟩
    unfold edgeInputCropImplied; split; · rfl
    · rw [hOb0Rk, hExCr]; dsimp only; rw [hVd]; simp [hSlNone, hCcImp]

/-- Pure preimage lemma for a backward `AliasEdgeValid` transform: given `offVals`, `sliceVals`,
    and a parent coordinate `c` matching `sliceVals`, there exists a canonical child coordinate
    `cSrc` (`cSrc.length = childRank`) with `evalEdgeMap tr parentRank offVals sliceVals cSrc = canonCoord parentRank c`. -/
theorem exists_preimage_evalEdgeMap {tr : AliasTransform} {childRank parentRank : Nat}
    {offVals : List Int} {sliceVals : List (Option Int)} {slices : List (Option Expr)}
    (hLenS : slices.length = sliceVals.length)
    (hSomeMatch : ∀ d : Nat, (slices[d]?.bind id).isSome = (sliceVals[d]?.bind id).isSome)
    (hEk : match tr.emitKind with
      | .cropOnly _ => childRank = parentRank
      | .sliceView sl => sl = slices ∧ slices.length ≤ parentRank ∧ childRank + slices.countP Option.isSome = parentRank
      | .transposeView perm _ => childRank = parentRank ∧ isBijectivePerm childRank perm = true
      | .shiftedMakeBuffer _ _ => childRank = parentRank)
    (c : Coord)
    (hMatch : ∀ d v, sliceVals[d]? = some (some v) → c.getD d 0 = v) :
    ∃ cSrc : Coord, cSrc.length = childRank ∧
      evalEdgeMap tr parentRank offVals sliceVals cSrc = canonCoord parentRank c := by
  cases hEt : tr.emitKind with
  | cropOnly _ =>
    simp only [hEt] at hEk; refine ⟨canonCoord childRank c, by simp [canonCoord], ?_⟩
    simp only [evalEdgeMap, canonCoord, hEt]; exact List.map_congr_left fun d hd => by rw [List.mem_range] at hd; simp [List.getD_eq_getElem?_getD, List.getElem?_range (by omega : d < childRank)]
  | sliceView sl =>
    simp only [hEt] at hEk; rcases hEk with ⟨rfl, hSlLe, hSum⟩; refine ⟨(List.range childRank).map (fun k => (dropSlicedCoords sl c).getD k 0), by simp, ?_⟩
    simp only [evalEdgeMap, canonCoord, hEt]; exact evalEdgeMap_ins_of_dropSlicedCoords hLenS hSomeMatch hSlLe hMatch fun k hk => by simp [List.getD_eq_getElem?_getD, List.getElem?_range (by omega : k < childRank)]
  | transposeView perm _ =>
    simp only [hEt] at hEk; rcases hEk with ⟨hRkEq, hBij⟩; obtain ⟨_, _, _, hPSurj⟩ := isBijectivePerm_spec hBij
    refine ⟨(List.range childRank).map fun sd => c.getD ((perm.getD sd none).getD 0) 0, by simp, ?_⟩
    simp only [evalEdgeMap, canonCoord, hEt]
    exact List.map_congr_left fun pd hpd => by obtain ⟨sd, hsdLt, hPermAt⟩ := hPSurj pd (by rw [List.mem_range] at hpd; omega); rw [isBijectivePerm_find? hBij hPermAt]; simp [List.getD_eq_getElem?_getD, List.getElem?_range hsdLt, hPermAt]
  | shiftedMakeBuffer _ _ =>
    simp only [hEt] at hEk; refine ⟨(List.range childRank).map fun d => c.getD d 0 - offVals.getD d 0, by simp, ?_⟩
    simp only [evalEdgeMap, canonCoord, hEt]; exact List.map_congr_left fun d hd => by rw [List.mem_range] at hd; simp [List.getD_eq_getElem?_getD, List.getElem?_range (by omega : d < childRank)]

private theorem dropSlicedCoords_getD (slices : List (Option Expr)) (c : Coord) (d : Nat) :
    (dropSlicedCoords slices c).getD d 0 = c.getD (unslicedDim slices d) 0 := by
  let step := fun (acc : Nat) (p : Option Expr × Nat) => if p.2 ≤ acc && p.1.isSome then acc + 1 else acc
  have hShift : ∀ (xs : List (Option Expr)) (st od : Nat), (xs.zipIdx (st + 1)).foldl step (od + 1) = (xs.zipIdx st).foldl step od + 1 := by
    intro xs; induction xs with | nil => intros; rfl | cons x _ ih =>
    intro st od; simp only [List.zipIdx_cons, List.foldl_cons, step, show (st + 1 ≤ od + 1 && x.isSome) = (st ≤ od && x.isSome) by cases x <;> simp]
    split <;> [exact ih (st + 1) (od + 1); exact ih (st + 1) od]
  have hZero : ∀ (xs : List (Option Expr)) (st : Nat), 1 ≤ st → (xs.zipIdx st).foldl step 0 = 0 := by
    intro xs; induction xs with | nil => intros; rfl | cons x _ ih =>
    intro st hst; simp only [List.zipIdx_cons, List.foldl_cons, step, show (st ≤ 0 && x.isSome) = false by cases x <;> simp; omega]; exact ih (st + 1) (by omega)
  induction slices generalizing c d with
  | nil => simp [dropSlicedCoords_nil_eq, unslicedDim]
  | cons s? rest ih =>
    cases c with | nil => simp [dropSlicedCoords] | cons x xs =>
    cases s? with
    | none =>
      rw [dropSlicedCoords_cons_none]; cases d with
      | zero => simp [show unslicedDim (none :: rest) 0 = 0 from hZero rest 1 (Nat.le_refl 1)]
      | succ d' => rw [show unslicedDim (none :: rest) (d' + 1) = unslicedDim rest d' + 1 from hShift rest 0 d', List.getD_cons_succ]; exact ih xs d'
    | some e => rw [dropSlicedCoords_cons_some, show unslicedDim (some e :: rest) d = unslicedDim rest d + 1 from hShift rest 0 d, List.getD_cons_succ]; exact ih xs d

/-- Unpadded `evalCopyInputAt` (`padBuf? = none`) depends only on the first `dstRank` coordinates
    of `c` (so `evalCopyInputAt ... c = evalCopyInputAt ... (canonCoord dstRank c)`). -/
theorem evalCopyInputAt_canonCoord {fnEnv : PureExprEnv} {ρ : Env} {o : FuncOutput}
    {inp : FuncInput} {srcMB : MathBuf} {dstRank : Nat}
    (hOCLe : inp.outputCrop.length ≤ dstRank)
    (hOSLe : inp.outputSlice.length ≤ dstRank)
    (hUnslLt : ∀ d < o.dims.length, unslicedDim inp.outputSlice d < dstRank)
    (c : Coord) :
    evalCopyInputAt fnEnv ρ o inp srcMB none (canonCoord dstRank c) =
      evalCopyInputAt fnEnv ρ o inp srcMB none c := by
  have hAg : ∀ d < dstRank, (canonCoord dstRank c).getD d 0 = c.getD d 0 := fun d hd => canonCoord_getD hd c
  have hBindEq : bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice (canonCoord dstRank c)) =
      bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice c) :=
    bindOutputCoords_congr ρ o.dims fun d hd => by rw [dropSlicedCoords_getD, dropSlicedCoords_getD, hAg _ (hUnslLt d hd)]
  have hIf : ∀ {a b : Bool} {x y : Option Val}, a = b → x = y → (if !a then none else x) = (if !b then none else y) := by rintro _ _ _ _ rfl rfl; rfl
  unfold evalCopyInputAt; dsimp only; refine hIf ?_ (hIf ?_ (by rw [hBindEq]))
  · apply Bool.eq_iff_iff.mpr; simp only [List.all_eq_true]
    exact forall_congr' fun ⟨_, d⟩ => imp_congr_right fun hp => by obtain ⟨idx, hidx, hgp⟩ := List.getElem_of_mem hp; rw [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at hgp; rcases hgp with ⟨_, rfl⟩; rw [hAg idx (Nat.lt_of_lt_of_le (by simpa using hidx) hOSLe)]
  · cases hEv : evalPureBox fnEnv ρ inp.outputCrop with | error _ => rfl | ok box =>
    have hLenB := (evalPureBox_getElem?_ok hEv).1; apply Bool.eq_iff_iff.mpr; rw [coordInOptBox_iff, coordInOptBox_iff]
    exact ⟨fun hc d lo? hi? hd => hAg d (by have := (List.getElem?_eq_some_iff.mp hd).1; omega) ▸ hc d lo? hi? hd,
      fun hc d lo? hi? hd => by rw [hAg d (by have := (List.getElem?_eq_some_iff.mp hd).1; omega)]; exact hc d lo? hi? hd⟩

/-- Helper: any eliminated unpadded copy edge has well-defined `outputSlice` evaluation in `env`. -/
theorem SimInv.eliminatedEdge_sliceOk {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    {idx : Nat} {sinp : SanitizedFuncInput}
    (hSinpAt : sf.inputs[idx]? = some sinp)
    (hElim : ctx.al.forest.isEliminatedEdge sf.orig.id idx = true) :
    ∃ sliceVals, evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} sinp.outputSlice = .ok (sliceVals, {}) := by
  have hv := ctx.ha.resolved_valid; have hSfP := ctx.ha.sanFuncs_props sf hsf
  have hIdxLtO : idx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hSinpAt).1; have := hSfP.inputs_len; omega
  have hInpP := hSfP.inputProps idx sinp sf.orig.inputs[idx] hSinpAt (List.getElem?_eq_getElem hIdxLtO)
  obtain ⟨cE, pE, trE, _, _, _, hMemE, _, _, _, _, _, _, epE⟩ := eliminatedEdge_unpack hsf hSinpAt hElim
  cases htf : trE.isForward with
  | true => exact ⟨_, evalOptIntExprList_of_all_none (epE.fwd_noSlice htf)⟩
  | false =>
    obtain ⟨bc, _, hfbc, _, _, _, _, hClsC⟩ := hInv.lookupCopyBuf hLiveComp hsf hComp (hInpP.orig_eq ▸ List.getElem_mem hIdxLtO)
    have hbcM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbc
    have hParC : ctx.al.forest.parentOf? bc.sym = some (pE, trE) := by rw [hbcM.2, epE.bwd_sinp_buf htf]; exact (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hMemE
    rcases hClsC with ⟨_, hkI, _⟩ | ⟨cb, hcb, _⟩ | ⟨_, infoC, hLvC, _⟩
    · rw [ctx.parentOf?_none_of_extOrConst (Or.inl (hbcM.2.symm ▸ List.mem_of_getElem? hkI))] at hParC; cases hParC
    · rw [ctx.parentOf?_none_of_extOrConst (Or.inr (Or.inr ⟨bc, hbcM.2 ▸ hfbc, by simp [hcb]⟩))] at hParC; cases hParC
    · obtain ⟨sliceVals, hSlSan⟩ := ((hInv.hLiveProps bc infoC (hbcM.2 ▸ hfbc) hLvC).hEdgeMap pE trE hParC).slice_eval
      have hSlEnv := mapM_optEvalPureInt_scope0 hInv.hAg0 epE.outputSlice_safe hSlSan
      rw [epE.bwd_outputSlice_eq htf] at hSlEnv; obtain ⟨hLen, hMap⟩ := list_mapM_except_ok_iff.mp hSlEnv
      refine ⟨sliceVals, (evalOptIntExprList_getElem_iff hInpP.outputSlice_safe.1).mpr ⟨hLen, fun d oe ov h1 h2 => ?_⟩⟩
      have hEv := hMap d oe ov h1 h2
      cases oe with
      | none => simp only [Except.ok.injEq] at hEv; subst ov; trivial
      | some e => cases h0 : evalPureInt ctx.opEnv.exprFns env e with | error _ => simp [h0, Except.map] at hEv | ok v => simp only [h0, Except.map, Except.ok.injEq] at hEv; subst ov; exact h0

/-- If `evalCopyInputAt` returns `some v`, both `outputSlice` and `outputCrop` succeeded. -/
theorem evalCopyInputAt_slice_hit_of_some {fnEnv : PureExprEnv} {ρ : Env} {o : FuncOutput}
    {inp : FuncInput} {srcBuf : MathBuf} {padBuf? : Option MathBuf} {c : Coord} {v : Val}
    (h : evalCopyInputAt fnEnv ρ o inp srcBuf padBuf? c = some v) :
    (inp.outputSlice.zipIdx.all fun (sliceE?, d) =>
      match sliceE? with
      | none => true
      | some e => match evalPureInt fnEnv ρ e with | .ok val => c.getD d 0 == val | .error _ => false) = true ∧
    ∃ eOC, evalPureBox fnEnv ρ inp.outputCrop = .ok eOC ∧ MathBuf.CoordInOptBox eOC c := by
  by_cases hSl : SliceHit fnEnv ρ inp.outputSlice c = true
  · cases hEvOC : evalPureBox fnEnv ρ inp.outputCrop with
    | error _ => unfold evalCopyInputAt at h; simp [hEvOC] at h
    | ok eOC =>
      by_cases hIn : MathBuf.coordInOptBox eOC c = true
      · exact ⟨hSl, eOC, rfl, (coordInOptBox_iff eOC c).mp hIn⟩
      · rw [evalCopyInputAt_none_of_outCrop_false hEvOC (Bool.eq_false_iff.mpr hIn)] at h; cases h
  · rw [evalCopyInputAt_none_of_slice_false (Bool.eq_false_iff.mpr hSl)] at h; cases h

/-- Evaluate `evalCopyInputAt` directly when `outputSlice`, `outputCrop`, `bounds`, and `inputCrop` all hit. -/
theorem evalCopyInputAt_eq_of_hit' {fnEnv : PureExprEnv} {ρ : Env} {o : FuncOutput}
    {inp : FuncInput} {srcBuf : MathBuf} {padBuf? : Option MathBuf} {c : Coord}
    {eOC : List (Option Int × Option Int)} {cSrc : Coord} {eIC : List (Option Int × Option Int)}
    (hSl : (inp.outputSlice.zipIdx.all fun (sliceE?, d) =>
      match sliceE? with
      | none => true
      | some e => match evalPureInt fnEnv ρ e with | .ok val => c.getD d 0 == val | .error _ => false) = true)
    (hEvOC : evalPureBox fnEnv ρ inp.outputCrop = .ok eOC)
    (hcOC : MathBuf.CoordInOptBox eOC c)
    (hSrcOpt : inp.bounds.mapM (fun iv => match iv.min with
      | some e => (evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice c)) e).toOption
      | none => none) = some cSrc)
    (hEvIC : evalPureBox fnEnv ρ inp.inputCrop = .ok eIC)
    (hcIC : MathBuf.CoordInOptBox eIC cSrc) :
    evalCopyInputAt fnEnv ρ o inp srcBuf padBuf? c =
      if srcBuf.containsCoord cSrc then srcBuf.data cSrc
      else match padBuf? with | some padBuf => padBuf.data c | none => none := by
  rw [evalCopyInputAt_eq_of_hit hSl hEvOC ((coordInOptBox_iff eOC c).mpr hcOC) hSrcOpt hEvIC, (coordInOptBox_iff eIC cSrc).mpr hcIC]; rfl

private theorem evalCopyInputAt_eq_none_of_miss {fnEnv : PureExprEnv} {ρ : Env} {o : FuncOutput}
    {inp : FuncInput} {srcBuf : MathBuf} {padBuf? : Option MathBuf} {c : Coord}
    (hMiss : ¬ (SliceHit fnEnv ρ inp.outputSlice c = true ∧ ∃ eOC, evalPureBox fnEnv ρ inp.outputCrop = .ok eOC ∧ MathBuf.CoordInOptBox eOC c)) :
    evalCopyInputAt fnEnv ρ o inp srcBuf padBuf? c = none := by
  cases h : evalCopyInputAt fnEnv ρ o inp srcBuf padBuf? c with | none => rfl | some _ => exact absurd (evalCopyInputAt_slice_hit_of_some h) hMiss
private theorem readBuf_view_eq_coords (h : Heap) {b₁ b₂ : BufferVal} {c₁ c₂ : Coord}
    (hc₁ : b₁.ContainsCoord c₁) (hBk : b₁.backing = b₂.backing) (hc₂ : b₂.ContainsCoord c₂)
    (hMap : b₁.toAllocCoord c₁ = b₂.toAllocCoord c₂) : h.readBuf b₁ c₁ = h.readBuf b₂ c₂ := by
  unfold Heap.readBuf; rw [(containsCoord_iff b₁ c₁).mpr hc₁, (containsCoord_iff b₂ c₂).mpr hc₂, hBk, hMap]

/-! #### Decomposed `eliminatedEdge_matches_heap` -/

private structure ElimEdgeCtx (ctx : SimCtx) (r : LoopRef) (env : Env) (live : LiveMap) (done : DonePred) (st : RuntimeState)
    (sf : SanitizedFunc) (copyOp : Option CopyOpId) (o : FuncOutput) (idx : Nat) (sinp : SanitizedFuncInput)
    (dstBuf0 : BufferVal) (obR : BoxExpr) (eobR : List (Option Int × Option Int)) (srcMB : MathBuf) (c : Coord) (eOC : List (Option Int × Option Int))
    (cE pE : Var) (trE : AliasTransform) (chE paE : BufferNode) (bd : BufferExpr) : Prop where
  hInv : SimInv ctx r env live done st
  hLiveComp : ∀ b, IsInternalBuf ctx.spec b → ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true
  hPre : PreFuncInputsDone ctx r env done sf.orig
  hDstDom : ∀ c' : Coord, dstBuf0.ContainsCoord c' ↔ MathBuf.CoordInOptBox eobR c'
  hDstProps : CopyDstProps ctx live o dstBuf0
  epE : AliasEdgeProps ctx.spec ctx.fp ctx.al.forest cE pE trE chE paE sf sinp o
  hFunc : sf ∈ ctx.ap.sanFuncs ∧ sf.orig.kind = .copy copyOp false ∧ sf.orig.outputs = [o] ∧ ctx.ap.resolved.computeAt sf.orig.id = r ∧ IsMutableRoot ctx o.buffer
  hEdge : sf.inputs[idx]? = some sinp ∧ ctx.al.forest.isEliminatedEdge sf.orig.id idx = true ∧ (cE, pE, trE) ∈ ctx.al.forest.parentOf ∧ trE.inputIdx = idx ∧ trE.isPadded = false ∧ ctx.ap.findNode? cE = some chE ∧ ctx.ap.findNode? pE = some paE
  hHit : ctx.fp.curBoundsAt r o.buffer = some obR ∧ evalPureBox ctx.opEnv.exprFns env obR = .ok eobR ∧ ctx.valMap sinp.orig.buffer = some srcMB ∧ dstBuf0.ContainsCoord c ∧ SliceHit ctx.opEnv.exprFns env sinp.outputSlice c = true ∧ evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok eOC ∧ MathBuf.CoordInOptBox eOC c
  hOut : ctx.spec.findBuffer? o.buffer = some bd ∧ o.dims.Nodup ∧ ∀ inp ∈ sf.orig.inputs, inp.outputCrop.length ≤ bd.dims.length ∧ inp.outputSlice.length ≤ bd.dims.length ∧ ∀ d < o.dims.length, unslicedDim inp.outputSlice d < bd.dims.length

section ElimEdgeSec
variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
  {sf : SanitizedFunc} {copyOp : Option CopyOpId} {o : FuncOutput} {idx : Nat} {sinp : SanitizedFuncInput}
  {dstBuf0 : BufferVal} {obR : BoxExpr} {eobR : List (Option Int × Option Int)} {srcMB : MathBuf} {c : Coord} {eOC : List (Option Int × Option Int)}
  {cE pE : Var} {trE : AliasTransform} {chE paE : BufferNode} {bd : BufferExpr}
local notation "EECtx" => ElimEdgeCtx ctx r env live done st sf copyOp o idx sinp dstBuf0 obR eobR srcMB c eOC cE pE trE chE paE bd

private theorem ElimEdgeCtx.hSfP (E : EECtx) : SanFuncProps ctx.spec ctx.ap sf := ctx.ha.sanFuncs_props sf E.hFunc.1
private theorem ElimEdgeCtx.hIdxLtO (E : EECtx) : idx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp E.hEdge.1).1; have := E.hSfP.inputs_len; omega
private theorem ElimEdgeCtx.hInpP (E : EECtx) : SanFuncInputProps ctx.spec ctx.ap sf sinp (sf.orig.inputs[idx]'E.hIdxLtO) := E.hSfP.inputProps idx sinp _ E.hEdge.1 (List.getElem?_eq_getElem E.hIdxLtO)
private theorem ElimEdgeCtx.hSinpMemOrig (E : EECtx) : sinp.orig ∈ sf.orig.inputs := E.hInpP.orig_eq ▸ List.getElem_mem E.hIdxLtO
private theorem ElimEdgeCtx.srcInternal (E : EECtx) (hSameRoot : ctx.al.forest.findRoot sinp.orig.buffer = ctx.al.forest.findRoot o.buffer) :
    ∃ bs infoS, ctx.spec.findBuffer? sinp.orig.buffer = some bs ∧ bs.sym = sinp.orig.buffer ∧
      IsInternalBuf ctx.spec bs ∧ live bs.sym = some infoS ∧ IsMutableRoot ctx bs.sym ∧ LiveBufValid ctx r env live done st bs infoS := by
  obtain ⟨bs, _, hfbs, _, _, _, _, hCls⟩ := E.hInv.lookupCopyBuf E.hLiveComp E.hFunc.1 E.hFunc.2.2.2.1 E.hSinpMemOrig
  have hbsM := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfbs
  have hMutS : IsMutableRoot ctx bs.sym := by rw [IsMutableRoot, hbsM.2, hSameRoot]; exact E.hFunc.2.2.2.2
  rcases hCls with ⟨_, hkI, _⟩ | ⟨cb, hcb, _⟩ | ⟨hIntS, infoS, hLvS, _⟩
  · have hIn := List.mem_of_getElem? hkI; rw [← findRoot_of_parentOf?_none (ctx.parentOf?_none_of_extOrConst (Or.inl hIn)), ← hbsM.2] at hIn; exact absurd hIn hMutS.1
  · have := hMutS.2 bs (by rw [findRoot_of_parentOf?_none (ctx.parentOf?_none_of_extOrConst (Or.inr (Or.inr ⟨bs, hbsM.2 ▸ hfbs, by simp [hcb]⟩)))]; exact hbsM.2 ▸ hfbs); simp [hcb] at this
  · exact ⟨bs, infoS, hfbs, hbsM.2, hIntS, hLvS, hMutS, E.hInv.hLiveProps bs infoS (hbsM.2 ▸ hfbs) hLvS⟩

private theorem ElimEdgeCtx.srcReady (E : EECtx) {bs : BufferExpr} {infoS : LiveBufInfo} {cSrc : Coord}
    (hfbs : ctx.spec.findBuffer? sinp.orig.buffer = some bs) (hIntS : IsInternalBuf ctx.spec bs) (hLvS : live bs.sym = some infoS) (hMutS : IsMutableRoot ctx bs.sym)
    (hBndEv : (sinp.bounds.mapM fun iv => match iv.min with | some e => evalPureInt ctx.opEnv.exprFns (bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice c)) e | none => .error .outOfBounds) = .ok cSrc) :
    infoS.fullBuf.ContainsCoord cSrc ∧ st.heap.readBuf infoS.fullBuf cSrc = evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sinp.orig srcMB none c := by
  have hv := ctx.ha.resolved_valid; have hbsM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbs
  have hLPS := E.hInv.hLiveProps bs infoS (hbsM.2 ▸ hfbs) hLvS; have hSinpMem : sinp ∈ sf.inputs := List.mem_of_getElem? E.hEdge.1
  have hPts := (E.hSfP.copyProps copyOp false E.hFunc.2.1).point_bounds sinp hSinpMem
  have hBndMap : (sinp.bounds.map fun iv => iv.min.getD (.const 0)).mapM (evalPureInt ctx.opEnv.exprFns (bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice c))) = .ok cSrc := by
    rw [pointBox_mapM_min_eq fun iv hiv => let ⟨e, hm, _⟩ := hPts iv hiv; ⟨e, hm⟩]; exact hBndEv
  have hBoxSan := (pointBox_eval_iff_mapM fun iv hiv => let ⟨e, h1, h2, _⟩ := hPts iv hiv; ⟨e, h1, h2⟩).mpr hBndMap
  have hOrigPts := (hv.copy_struct sf.orig E.hSfP.orig_mem copyOp false E.hFunc.2.1).2.1 sinp.orig E.hSinpMemOrig
  have hSrcOptOrig := pointBox_optMapM_of_mapM (fun iv hiv => let ⟨e, h1, _⟩ := hOrigPts iv hiv; ⟨e, h1⟩)
    ((pointBox_eval_iff_mapM hOrigPts).mp (by rwa [dropSlicedCoords_eq_of_shape c fun d => E.hInpP.orig_eq ▸ E.hInpP.outputSlice_isSome d, evalPureBox_sanBounds_eq ctx.ha ctx.hSan E.hInv.hAg0 E.hFunc.1 hSinpMem (by simp [E.hFunc.2.2.1])] at hBoxSan))
  have hUnpImp : edgeInputCropImplied o bd.dims.length sinp.orig = true := by
    have hU := E.epE.unpadded_inputCrop_safe E.hEdge.2.2.2.2.1; unfold unpaddedInputCropSafe at hU; rw [E.hFunc.2.2.1] at hU; dsimp only at hU; rw [ctx.ha.spec_eq, E.hOut.1] at hU; exact hU
  obtain ⟨inCropBox, hEvICRoot, hcIC⟩ := edgeInputCropImplied_sound hUnpImp E.hOut.2.1 (E.hInpP.orig_eq ▸ E.hInpP.orig_outputCrop_pure ctx.hSan)
    (by rw [E.hInpP.orig_eq, ← E.hInpP.eval_outputCrop ctx.hSan, ← evalPureBox_agreeOn_scope E.hInpP.outputCrop_safe E.hInv.hAg0]; exact E.hHit.2.2.2.2.2.1) E.hHit.2.2.2.2.2.2 hSrcOptOrig
  have hEvIC : evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok inCropBox := by
    rw [evalPureBox_agreeOn_scope E.hInpP.inputCrop_safe E.hInv.hAg0, E.hInpP.eval_inputCrop ctx.hSan, ← E.hInpP.orig_eq]; exact hEvICRoot
  cases hProd : ctx.spec.findProducer? bs.sym with | none => have := hIntS.hasProducer; simp [hProd] at this | some prod =>
  have hInAnc := input_in_scopeBounds_of_anc ctx.hf E.hFunc.1 E.hInv.hr (by rw [E.hFunc.2.2.2.1]; exact LoopNest.Ancestor.refl r)
    E.hInv.foldIntEnv E.hInv.hAncLV (outBoxesR := [obR]) (by simp [E.hFunc.2.2.1, E.hHit.1, bind, Option.bind, pure])
    (eOutBoxesR := [eobR]) rfl (fun k' ob eob h1 h2 => by cases k' with | zero => simp at h1 h2; subst ob; subst eob; exact E.hHit.2.1 | succ _ => simp at h1)
    (j := 0) (by simp [E.hFunc.2.2.1]) rfl ((E.hDstDom c).mp E.hHit.2.2.2.1) hSinpMem hfbs hIntS.notInput hIntS.notConst hProd hBoxSan hEvIC (pointBox_coordInOptBox cSrc) hcIC
  obtain ⟨r_anc, inBoxAnc, eInAnc, hAncR, hAncP, hInBoxAnc, hEvInAnc, hDoneAnc⟩ := E.hPre sinp.orig E.hSinpMemOrig bs prod hfbs hIntS hProd hMutS
  obtain ⟨allocBox, eAllocBox, hAllocBox, hEvAlloc, hFullIff, _⟩ := (hLPS.hMutable (hLPS.hRootSym ▸ hMutS.1) (hLPS.hRootSym ▸ hMutS.2)).allocBox_ok
  obtain ⟨_, _, _, hStAncR⟩ := E.hInv.hLiveSound bs.sym infoS hLvS
  have hcFullS : infoS.fullBuf.ContainsCoord cSrc := (hFullIff cSrc).mpr (hInAnc _ hStAncR (LoopNest.Ancestor.trans (hv.storeAt_internal_valid bs hIntS.mem hIntS.notInput hIntS.notOutput hIntS.notConst prod hProd).2.1
    (hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.2) allocBox eAllocBox hAllocBox hEvAlloc)
  have hSrcMBCont : srcMB.ContainsCoord cSrc := by
    obtain ⟨mb0, hmb0, hDom0⟩ := ctx.hIntDom_at bs hIntS; rw [hbsM.2, E.hHit.2.2.1, Option.some.injEq] at hmb0; subst mb0
    rcases hDom0 with hAllC | ⟨box0, eBox0, hBox0, hEvBox0, hDomBox⟩
    · exact hAllC cSrc
    · obtain ⟨box0', hBox0', _, hSafe0, _⟩ := ctx.ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) bs hIntS.mem
      rw [hBox0, Option.some.injEq] at hBox0'; subst box0'
      exact hDomBox cSrc (hInAnc 0 (LoopNest.root_ancestor hv.tree_wf E.hInv.hr) (LoopNest.root_ancestor hv.tree_wf (hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.1) box0 eBox0 hBox0 ((evalPureBox_agreeOn_scope hSafe0 E.hInv.hAg0).trans hEvBox0))
  refine ⟨hcFullS, ((hLPS.hValDone srcMB (hbsM.2 ▸ E.hHit.2.2.1)).done_cell cSrc hcFullS (hDoneAnc cSrc (hInAnc r_anc hAncR hAncP inBoxAnc eInAnc hInBoxAnc hEvInAnc))).1.trans ?_⟩
  rw [(evalCopyInputAt_san_eq ctx.ha ctx.hSan E.hInv.hAg0 E.hFunc.1 E.hFunc.2.1 hSinpMem (by simp [E.hFunc.2.2.1]) (E.hInv.eliminatedEdge_sliceOk E.hLiveComp E.hFunc.1 E.hFunc.2.2.2.1 E.hEdge.1 E.hEdge.2.1) srcMB none c).symm,
    evalCopyInputAt_eq_of_hit' (inp := sinp.toFuncInput) E.hHit.2.2.2.2.1 E.hHit.2.2.2.2.2.1 E.hHit.2.2.2.2.2.2 (pointBox_optMapM_of_mapM (fun iv hiv => let ⟨e, hm, _⟩ := hPts iv hiv; ⟨e, hm⟩) hBndMap) hEvIC hcIC,
    (mathBuf_containsCoord_iff srcMB cSrc).mpr hSrcMBCont]; rfl

private theorem ElimEdgeCtx.fwd_matches (E : EECtx) (htf : trE.isForward = true) :
    st.heap.readBuf dstBuf0 c = evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sinp.orig srcMB none c ∧
    ∀ (j : Nat) (other : SanitizedFuncInput) (otherMB : MathBuf), j ≠ idx → sf.inputs[j]? = some other → evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o other.orig otherMB none c = none := by
  have hPEq := E.epE.fwd_sinp_buf htf; have hCEq := E.epE.fwd_out_buf htf
  have hLen1 : sf.inputs.length = 1 := by
    have hM := E.epE.unpadded_isMulti E.hEdge.2.2.2.2.1; rw [E.epE.fwd_notMulti htf] at hM
    have : ¬ sf.inputs.length > 1 := fun h => by rw [decide_eq_true_eq.mpr h] at hM; cases hM
    have := (List.getElem?_eq_some_iff.mp E.hEdge.1).1; omega
  rcases E.hDstProps with ⟨_, _, hj, _⟩ | ⟨bD, infoD, hfbD, _, hLvD, rfl⟩
  · have hP := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr E.hEdge.2.2.1
    rw [← hCEq, ctx.parentOf?_none_of_extOrConst (Or.inr (Or.inl (List.mem_of_getElem? hj)))] at hP; cases hP
  · have hbMD := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfbD; have hLPD := E.hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
    have hSameR : ctx.al.forest.findRoot sinp.orig.buffer = ctx.al.forest.findRoot o.buffer := by rw [hPEq, hCEq]; exact (ctx.hal.acyclic cE pE trE E.hEdge.2.2.1).2.symm
    obtain ⟨bs, infoS, hfbs, hbsSym, hIntS, hLvS, hMutS, hLPS⟩ := E.srcInternal hSameR
    obtain ⟨pNode, offVals, sliceVals, hpNode, hOffSan, hSlSan, hEdgeToRoot⟩ :=
      (hLPD.hEdgeMap pE trE (by rw [hbMD.2, hCEq]; exact (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr E.hEdge.2.2.1)).unpack
    set cP := evalEdgeMap trE pNode.expr.dims.length offVals sliceVals c
    obtain ⟨hcFullS, hRdS⟩ := E.srcReady hfbs hIntS hLvS hMutS (cSrc := cP) (by
      dsimp only [cP]; rw [dropSlicedCoords_of_all_none (E.epE.fwd_noSlice htf) c, ← Option.some.inj (E.hEdge.2.2.2.2.2.2.symm.trans hpNode)]
      exact E.epE.coord_eq_fwd htf ctx.opEnv.exprFns env offVals sliceVals (mapM_evalPureInt_scope0 E.hInv.hAg0 E.epE.offsets_safe hOffSan) (mapM_optEvalPureInt_scope0 E.hInv.hAg0 E.epE.outputSlice_safe hSlSan) c)
    have hToRootEq : infoD.toRoot c = infoS.toRoot cP := by
      rcases hEdgeToRoot with ⟨pInfo, hLvP, hEqP⟩ | ⟨hLvNone, _, _⟩
      · rw [← hPEq, ← hbsSym, hLvS, Option.some.injEq] at hLvP; subst pInfo; exact hEqP c
      · rw [← hPEq, ← hbsSym, hLvS] at hLvNone; cases hLvNone
    refine ⟨(live_readBuf_eq_of_toRoot E.hInv hLPD hLPS (by rw [hLPD.hRootSym, hLPS.hRootSym, hbMD.2, hbsSym, hSameR]) (hbMD.2.symm ▸ E.hFunc.2.2.2.2) hMutS E.hHit.2.2.2.1 hcFullS hToRootEq).trans hRdS, fun j _ _ hne hj => ?_⟩
    exfalso; have := (List.getElem?_eq_some_iff.mp hj).1; have := (List.getElem?_eq_some_iff.mp E.hEdge.1).1; omega

private theorem ElimEdgeCtx.bwd_otherNone (E : EECtx) (htf : trE.isForward = false) {bs : BufferExpr} (hfbs : ctx.spec.findBuffer? sinp.orig.buffer = some bs)
    {j : Nat} {other : SanitizedFuncInput} {otherMB : MathBuf} (hne : j ≠ idx) (hj : sf.inputs[j]? = some other) :
    evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o other.orig otherMB none c = none := by
  have hv := ctx.ha.resolved_valid; have hCEq := E.epE.bwd_sinp_buf htf; have hPEq := E.epE.bwd_out_buf htf
  have hbdM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp E.hOut.1; have hbsM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbs
  have hIsMulti : trE.isMultiInput = true := by rw [E.epE.unpadded_isMulti E.hEdge.2.2.2.2.1]; have := (List.getElem?_eq_some_iff.mp hj).1; have := (List.getElem?_eq_some_iff.mp E.hEdge.1).1; exact decide_eq_true_eq.mpr (by omega)
  obtain ⟨rn, hRnF, hRnNI, hRnNC⟩ := ctx.mutRootNode (hPEq ▸ E.hFunc.2.2.2.2) (by
    rw [show ctx.al.forest.findRoot pE = ctx.al.forest.findRoot o.buffer by rw [← hPEq]]
    rcases E.hDstProps with ⟨_, _, hj0, _⟩ | ⟨bD, infoD, hfbD, _, hLvD, _⟩
    · rw [findRoot_of_parentOf?_none (ctx.parentOf?_none_of_extOrConst (Or.inr (Or.inl (List.mem_of_getElem? hj0))))]; exact ⟨bd, E.hOut.1⟩
    · have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD; have hLPD := E.hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
      rw [← hbMD.2, ← hLPD.hRootSym]; exact hLPD.root_has_buf)
  have hPStLt : paE.storeAt < ctx.spec.loops.size :=
    (findNode?_storeAt_lt ctx.hf E.hEdge.2.2.2.2.2.2 (Or.inr (Or.inr (Or.inr (by simp [← hPEq, (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨E.hSfP.orig_mem, o, by simp [E.hFunc.2.2.1], rfl⟩]))))).1
  obtain ⟨chAtPar, _, hChAtPar, _⟩ := ctx.hf.bounds_complete paE.storeAt hPStLt bs hbsM.1
  obtain ⟨paOrig, _, hPaOrig, _⟩ := ctx.hf.bounds_complete paE.storeAt hPStLt bd hbdM.1
  have hMIS := (((E.epE.mutRootProps rn hRnF hRnNI hRnNC).boundsProps chAtPar paOrig (by rw [← hCEq, ← hbsM.2]; exact hChAtPar) (by rw [← hPEq, ← hbdM.2]; exact hPaOrig)).multiInput_safe hIsMulti).2.2
  unfold multiInputSliceSafe at hMIS; rw [E.hEdge.2.2.2.1, E.hEdge.1] at hMIS; dsimp only at hMIS; simp only [Bool.and_eq_true] at hMIS
  have hjLt : j < sf.inputs.length := (List.getElem?_eq_some_iff.mp hj).1
  have hDisjJ : copyEdgesDisjoint sinp other paE.expr.dims.length = true := by
    have hAll := List.all_eq_true.mp hMIS.1.1 (other, j) (List.mem_iff_getElem.mpr ⟨j, by simp [hjLt], by rw [List.getElem_zipIdx, Nat.zero_add]; exact Prod.ext (Option.some.inj (by rw [← List.getElem?_eq_getElem hjLt, hj])) rfl⟩)
    simp_bool at hAll; exact hAll.resolve_left hne
  have hjLtO : j < sf.orig.inputs.length := by have := E.hSfP.inputs_len; omega
  have hInpPJ := E.hSfP.inputProps j other sf.orig.inputs[j] hj (List.getElem?_eq_getElem hjLtO)
  cases hEvORoot : evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o other.orig otherMB none c with | none => rfl | some _ =>
  exfalso; obtain ⟨hSlOrigHit, _⟩ := evalCopyInputAt_slice_hit_of_some hEvORoot
  have hSliceOkOther : ∃ sv, evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} other.outputSlice = .ok (sv, {}) := by
    obtain ⟨sv, hSvOrig⟩ := evalOptIntExprList_of_all_ok (hInpPJ.orig_eq ▸ hInpPJ.orig_outputSlice_pure ctx.hSan) fun s? hs? e he => by
      subst he; obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hs?; exact ⟨_, sliceHit_getElem? hSlOrigHit (by rw [List.getElem?_eq_getElem hd, hgd])⟩
    exact ⟨sv, by rw [evalOptIntExprList_agreeOn _ _ {} _ (fun w hw => E.hInv.hAg0 w (hInpPJ.outputSlice_safe.2.2 w hw)), hInpPJ.eval_outputSlice ctx.hSan, ← hInpPJ.orig_eq]; exact hSvOrig⟩
  rw [← evalCopyInputAt_san_eq ctx.ha ctx.hSan E.hInv.hAg0 E.hFunc.1 E.hFunc.2.1 (List.mem_of_getElem? hj) (by simp [E.hFunc.2.2.1]) hSliceOkOther otherMB none c] at hEvORoot
  obtain ⟨hSlJ, eOCJ, hEvOCJ, hcOCJ⟩ := evalCopyInputAt_slice_hit_of_some hEvORoot
  exact copyEdgesDisjoint_sound (boxSafe_true_of_scope E.hInpP.outputCrop_safe) (boxSafe_true_of_scope hInpPJ.outputCrop_safe)
    (fun _ hs? _ he => by subst he; exact optSlice_exprSafe E.hInpP.outputSlice_safe.1 E.hInpP.outputSlice_safe.2.1 (fun _ _ => trivial) hs?)
    (fun _ hs? _ he => by subst he; exact optSlice_exprSafe hInpPJ.outputSlice_safe.1 hInpPJ.outputSlice_safe.2.1 (fun _ _ => trivial) hs?)
    hDisjJ (fun _ _ => sliceHit_getElem? E.hHit.2.2.2.2.1) (fun _ _ => sliceHit_getElem? hSlJ) E.hHit.2.2.2.2.2.1 hEvOCJ E.hHit.2.2.2.2.2.2 hcOCJ

private theorem ElimEdgeCtx.bwd_matches (E : EECtx) (htf : trE.isForward = false) :
    st.heap.readBuf dstBuf0 c = evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sinp.orig srcMB none c ∧
    ∀ (j : Nat) (other : SanitizedFuncInput) (otherMB : MathBuf), j ≠ idx → sf.inputs[j]? = some other → evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o other.orig otherMB none c = none := by
  have hv := ctx.ha.resolved_valid; have hCEq := E.epE.bwd_sinp_buf htf; have hPEq := E.epE.bwd_out_buf htf; have hTrOSEq := E.epE.bwd_outputSlice_eq htf
  have hbdM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp E.hOut.1
  have hSameR : ctx.al.forest.findRoot sinp.orig.buffer = ctx.al.forest.findRoot o.buffer := by rw [hCEq, hPEq]; exact (ctx.hal.acyclic cE pE trE E.hEdge.2.2.1).2
  obtain ⟨bs, infoS, hfbs, hbsSym, hIntS, hLvS, hMutS, hLPS⟩ := E.srcInternal hSameR
  obtain ⟨pNode, offVals, sliceVals, hpNode, hOffSan, hSlSan, hEdgeToRoot⟩ :=
    (hLPS.hEdgeMap pE trE (by rw [hbsSym, hCEq]; exact (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr E.hEdge.2.2.1)).unpack
  have hPaEq : paE = pNode := Option.some.inj (E.hEdge.2.2.2.2.2.2.symm.trans hpNode)
  have hOffEnv := mapM_evalPureInt_scope0 E.hInv.hAg0 E.epE.offsets_safe hOffSan; have hSlEnv := mapM_optEvalPureInt_scope0 E.hInv.hAg0 E.epE.outputSlice_safe hSlSan
  obtain ⟨hLenS', hAllS⟩ := list_mapM_except_ok_iff.mp hSlEnv
  have hLenS : sinp.outputSlice.length = sliceVals.length := hTrOSEq ▸ hLenS'.symm
  have hSomeMatch : ∀ d : Nat, (sinp.outputSlice[d]?.bind id).isSome = (sliceVals[d]?.bind id).isSome := fun d => by
    by_cases hd : d < sinp.outputSlice.length
    · have hIt := hAllS d sinp.outputSlice[d] sliceVals[d] (by rw [hTrOSEq, List.getElem?_eq_getElem hd]) (List.getElem?_eq_getElem (by omega))
      rw [List.getElem?_eq_getElem hd, List.getElem?_eq_getElem (by omega)]
      cases h1 : sinp.outputSlice[d] with | none => simp only [h1, Except.ok.injEq] at hIt; rw [← hIt]; rfl | some e => cases h2 : evalPureInt ctx.opEnv.exprFns env e with | error _ => simp [h1, h2, Except.map] at hIt | ok v => simp only [h1, h2, Except.map, Except.ok.injEq] at hIt; rw [← hIt]; rfl
    · simp [List.getElem?_eq_none (by omega : sinp.outputSlice.length ≤ d), List.getElem?_eq_none (by omega : sliceVals.length ≤ d)]
  have hSlMatch : ∀ d v, sliceVals[d]? = some (some v) → c.getD d 0 = v := fun d v hdv => by
    have hdS : d < sinp.outputSlice.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; omega
    have hIt := hAllS d sinp.outputSlice[d] (some v) (by rw [hTrOSEq, List.getElem?_eq_getElem hdS]) hdv
    cases h1 : sinp.outputSlice[d] with | none => simp [h1] at hIt | some e => simp [h1, sliceHit_getElem? E.hHit.2.2.2.2.1 (by rw [List.getElem?_eq_getElem hdS, h1]), Except.map] at hIt; exact hIt
  have hEkPre : match trE.emitKind with
      | .cropOnly _ => chE.expr.dims.length = pNode.expr.dims.length
      | .sliceView sl => sl = sinp.outputSlice ∧ sinp.outputSlice.length ≤ pNode.expr.dims.length ∧ chE.expr.dims.length + sinp.outputSlice.countP Option.isSome = pNode.expr.dims.length
      | .transposeView perm _ => chE.expr.dims.length = pNode.expr.dims.length ∧ isBijectivePerm chE.expr.dims.length perm = true
      | .shiftedMakeBuffer _ _ => chE.expr.dims.length = pNode.expr.dims.length := by
    have hEkE := E.epE.emitKind_valid; rw [hPaEq] at hEkE; unfold AliasEdgeEmitKindValid at hEkE
    cases hEt : trE.emitKind <;> simp only [hEt] at hEkE
    · exact hEkE.rank_eq
    · exact ⟨hEkE.slices_eq, hEkE.slices_eq ▸ hEkE.slices_len_le, hEkE.slices_eq ▸ hEkE.rank_add⟩
    · exact ⟨hEkE.rank_eq, hEkE.bijective⟩
    · exact hEkE.rank_eq
  obtain ⟨cSrc, hCSrcLen, hEdgeMapEq⟩ := exists_preimage_evalEdgeMap hLenS hSomeMatch hEkPre c hSlMatch
  have hPNodeRk : pNode.expr.dims.length = bd.dims.length := by rw [(ctx.ha.nodeValid hbdM.1 (by rw [hbdM.2, hPEq]; exact hpNode)).expr_eq]
  have hBndCan := E.epE.coord_eq_bwd_left htf ctx.opEnv.exprFns env offVals sliceVals hOffEnv hSlEnv cSrc; dsimp only at hBndCan; rw [hPaEq, hEdgeMapEq] at hBndCan
  have hDropCan : bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice (canonCoord pNode.expr.dims.length c)) = bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice c) :=
    bindOutputCoords_congr env o.dims fun d hd => by
      rw [dropSlicedCoords_getD, dropSlicedCoords_getD, canonCoord_getD (by rw [unslicedDim_eq_of_isSome_eq (E.hInpP.orig_eq ▸ E.hInpP.outputSlice_len) (fun k => E.hInpP.orig_eq ▸ E.hInpP.outputSlice_isSome k), hPNodeRk]; exact (E.hOut.2.2 sinp.orig E.hSinpMemOrig).2.2 d hd)]
  rw [show (List.range chE.expr.dims.length).map (fun d => cSrc.getD d 0) = cSrc from List.ext_getElem (by simp [hCSrcLen]) fun d _ hd2 => by simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd2], hDropCan] at hBndCan
  obtain ⟨hcFullS, hRdS⟩ := E.srcReady hfbs hIntS hLvS hMutS hBndCan
  have hRdEq : st.heap.readBuf dstBuf0 c = st.heap.readBuf infoS.fullBuf cSrc := by
    rcases E.hDstProps with ⟨j, ob0, hj, hob0, _, _, hContPD, _, _, _⟩ | ⟨bD, infoD, hfbD, _, hLvD, rfl⟩
    · obtain ⟨hBkD, _, hMapD⟩ := hContPD c E.hHit.2.2.2.1; obtain ⟨hBkFS, _, hMapFS⟩ := hLPS.hFullToRoot cSrc hcFullS
      have hToRootS : infoS.toRoot cSrc = canonCoord pNode.expr.dims.length c :=
        hEdgeToRoot.elim (fun ⟨_, hLvP, _⟩ => absurd (hPEq.symm ▸ hj) (live_not_extOut E.hInv hLvP)) (fun ⟨_, _, hEqP⟩ => (hEqP cSrc).trans hEdgeMapEq)
      have hRootBuf := live_rootBuf_backing_eq_extOut E.hInv hLPS hMutS (by rw [hLPS.hRootSym, hbsSym, hSameR, findRoot_of_parentOf?_none (ctx.parentOf?_none_of_extOrConst (Or.inr (Or.inl (List.mem_of_getElem? hj))))]) hj hob0
      have hMapOb0Eq : ob0.toAllocCoord (canonCoord pNode.expr.dims.length c) = ob0.toAllocCoord c :=
        toAllocCoord_congr (ctx.extBuf_coordMapInRange ob0 (List.mem_append_right _ (List.mem_of_getElem? hob0))) fun d hd => canonCoord_getD (by have := ctx.hOutRank j o.buffer bd ob0 hj E.hOut.1 hob0; omega) c
      exact readBuf_view_eq_coords st.heap E.hHit.2.2.2.1 (hBkD.trans (hRootBuf.2.symm.trans hBkFS.symm)) hcFullS (by rw [hMapD, hMapFS, hRootBuf.1, hToRootS, hMapOb0Eq])
    · have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD; have hLPD := E.hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
      have hMutD := hLPD.hMutable (by rw [hLPD.hRootSym, hbMD.2]; exact E.hFunc.2.2.2.2.1) (by rw [hLPD.hRootSym, hbMD.2]; exact E.hFunc.2.2.2.2.2)
      refine live_readBuf_eq_of_toRoot E.hInv hLPD hLPS (by rw [hLPD.hRootSym, hLPS.hRootSym, hbMD.2, hbsSym, hSameR]) (hbMD.2.symm ▸ E.hFunc.2.2.2.2) hMutS E.hHit.2.2.2.1 hcFullS ?_
      rcases hEdgeToRoot with ⟨pInfo, hLvP, hEqP⟩ | ⟨hLvNone, _, _⟩
      · rw [← hPEq, ← hbMD.2, hLvD, Option.some.injEq] at hLvP; subst pInfo; rw [hEqP cSrc, hEdgeMapEq]
        exact (hMutD.toRoot_congr _ c fun d hd => canonCoord_getD (by have : bD = bd := Option.some.inj (hfbD.symm.trans E.hOut.1); subst bD; rw [hPNodeRk]; exact hd) c).symm
      · rw [← hPEq, ← hbMD.2, hLvD] at hLvNone; cases hLvNone
  exact ⟨hRdEq.trans hRdS, fun _ _ _ hne hj => E.bwd_otherNone htf hfbs hne hj⟩
end ElimEdgeSec

/-- Core Stage 3b soundness helper for any eliminated unpadded copy edge `(sf.orig.id, idx)`:
    whenever coordinate `c` in `dstBuf0` hits edge `sinp`'s `outputSlice` and `outputCrop`,
    (1) `st.heap.readBuf dstBuf0 c` ALREADY equals `evalCopyInputAt ... o sinp.orig srcMB none c`, and
    (2) NO other edge `j ≠ idx` of `sf` hits `c`. -/
theorem eliminatedEdge_matches_heap {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} (hk : sf.orig.kind = .copy copyOp false)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hMutO : IsMutableRoot ctx o.buffer)
    (hPre : PreFuncInputsDone ctx r env done sf.orig)
    {idx : Nat} {sinp : SanitizedFuncInput}
    (hSinpAt : sf.inputs[idx]? = some sinp)
    (hElim : ctx.al.forest.isEliminatedEdge sf.orig.id idx = true)
    {dstBuf0 : BufferVal} {obR : BoxExpr} {eobR : List (Option Int × Option Int)}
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
    {srcMB : MathBuf} (hSrcVM : ctx.valMap sinp.orig.buffer = some srcMB)
    {c : Coord} (hc0 : dstBuf0.ContainsCoord c)
    (hSlHit : ((sinp.outputSlice.zipIdx).all fun (sliceE?, d) =>
      match sliceE? with
      | none => true
      | some e => match evalPureInt ctx.opEnv.exprFns env e with | .ok v => c.getD d 0 == v | .error _ => false) = true)
    {eOC : List (Option Int × Option Int)}
    (hEvOC : evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok eOC)
    (hcOC : MathBuf.CoordInOptBox eOC c) :
    st.heap.readBuf dstBuf0 c = evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sinp.orig srcMB none c ∧
    ∀ (j : Nat) (other : SanitizedFuncInput) (otherMB : MathBuf),
      j ≠ idx → sf.inputs[j]? = some other →
      evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o other.orig otherMB none c = none := by
  obtain ⟨bd, hfbd, hDimsNd, _, _, hInOutValid⟩ := ctx.ha.resolved_valid.funcs_outputs_valid sf.orig (ctx.ha.sanFuncs_props sf hsf).orig_mem o (by simp [ho])
  obtain ⟨cE, pE, trE, chE, paE, oE, hMemE, _, hIdxE, hPadE, hChF, hPaF, hOutsE, epE⟩ := eliminatedEdge_unpack hsf hSinpAt hElim
  rw [ho, List.cons.injEq] at hOutsE; rcases hOutsE with ⟨rfl, _⟩
  have E : ElimEdgeCtx ctx r env live done st sf copyOp o idx sinp dstBuf0 obR eobR srcMB c eOC cE pE trE chE paE bd :=
    ⟨hInv, hLiveComp, hPre, hDstDom, hDstProps, epE, ⟨hsf, hk, ho, hComp, hMutO⟩, ⟨hSinpAt, hElim, hMemE, hIdxE, hPadE, hChF, hPaF⟩, ⟨hObR, hEvObR, hSrcVM, hc0, hSlHit, hEvOC, hcOC⟩, ⟨hfbd, hDimsNd, hInOutValid⟩⟩
  cases htf : trE.isForward with | true => exact E.fwd_matches htf | false => exact E.bwd_matches htf

/-! #### Unified `StmtSpec` Combinators & `emitCopy_spec` / `emitFunc_spec` -/

private theorem stmtSpec_filterMapZip {α : Type} {ctx : SimCtx} {env : Env}
    (xs : List α) (f : α → Nat → Option Stmt) (Inv : List α → RuntimeState → Prop)
    (hStep : ∀ pref a rest stCur, xs = pref ++ a :: rest → Inv pref stCur →
      match f a pref.length with | none => Inv (pref ++ [a]) stCur | some s => StmtSpec ctx env stCur s (Inv (pref ++ [a])))
    {st : RuntimeState} (h0 : Inv [] st) : StmtSpec ctx env st (Stmt.mkBlock ((xs.zipIdx).filterMap fun (a, i) => f a i)) (Inv xs) := by
  have hAux : ∀ (pref suff : List α) (stCur : RuntimeState), xs = pref ++ suff → Inv pref stCur →
      (∀ st', EvalStmts ctx.rtEnv env stCur ((suff.zipIdx pref.length).filterMap fun (a, i) => f a i) (.ok st') → Inv xs st') ∧
      (CompleteCtx ctx → ∃ st', EvalStmtsValid ctx.opEnv ctx.spec ctx.rtEnv env stCur ((suff.zipIdx pref.length).filterMap fun (a, i) => f a i) (.ok st')) := by
    intro pref suff; induction suff generalizing pref with
    | nil => intro stCur hSplit hI; simp at hSplit; subst hSplit; exact ⟨fun _ hEv => by cases hEv; exact hI, fun _ => ⟨stCur, .nil env stCur⟩⟩
    | cons a rest ih =>
      intro stCur hSplit hI; have hS := hStep pref a rest stCur hSplit hI
      have hSplit' : xs = (pref ++ [a]) ++ rest := by simpa using hSplit
      have hLen : (pref ++ [a]).length = pref.length + 1 := by simp
      simp only [List.zipIdx_cons, List.filterMap_cons]
      cases hf : f a pref.length with
      | none => rw [hf] at hS; exact hLen ▸ ih (pref ++ [a]) stCur hSplit' hS
      | some s =>
        rw [hf] at hS; exact ⟨fun st' hEv => by cases hEv with | cons_ok h1 hR => exact (ih _ _ hSplit' (hS.sound _ h1)).1 st' (hLen.symm ▸ hR),
          fun cctx => let ⟨_, hv1, hI1⟩ := hS.complete_post cctx; let ⟨st₂, hvR⟩ := (ih _ _ hSplit' hI1).2 cctx; ⟨st₂, .cons_ok hv1 (hLen ▸ hvR)⟩⟩
  exact ⟨fun st' hEv => (hAux [] xs st rfl h0).1 st' (evalStmt_mkBlock_iff.mp hEv), fun cctx => let ⟨st', hv⟩ := (hAux [] xs st rfl h0).2 cctx; ⟨st', evalStmtValid_mkBlock_of_evalStmtsValid _ hv⟩⟩

private structure CopyFuncCtx (isPadded : Bool) (ctx : SimCtx) (r : LoopRef) (env : Env) (live : LiveMap) (done : DonePred) (st : RuntimeState)
    (sf : SanitizedFunc) (copyOp : Option CopyOpId) (o : FuncOutput) (bd : BufferExpr) (inMBs : List MathBuf) (outMB0 : MathBuf) : Prop where
  hInv : SimInv ctx r env live done st
  hLiveComp : ∀ b, IsInternalBuf ctx.spec b → ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true
  hPre : PreFuncInputsDone ctx r env done sf.orig
  hFunc : sf ∈ ctx.ap.sanFuncs ∧ sf.orig.kind = .copy copyOp isPadded ∧ sf.orig.outputs = [o] ∧ ctx.ap.resolved.computeAt sf.orig.id = r ∧ ctx.spec.findBuffer? o.buffer = some bd ∧ ctx.spec.findProducer? o.buffer = some sf.orig
  hInOutValid : ∀ inp ∈ sf.orig.inputs, inp.outputCrop.length ≤ bd.dims.length ∧ inp.outputSlice.length ≤ bd.dims.length ∧ ∀ d < o.dims.length, unslicedDim inp.outputSlice d < bd.dims.length
  hVal : inMBs.length = sf.orig.inputs.length ∧ (∀ (i : Nat) (inp : FuncInput), sf.orig.inputs[i]? = some inp → ∃ b, ctx.valMap inp.buffer = some b ∧ inMBs[i]? = some b) ∧ ctx.valMap o.buffer = some outMB0 ∧ ∀ c, outMB0.data c = evalCopyFuncAt ctx.opEnv.exprFns ctx.rootEnv isPadded (sf.orig.inputs.zip inMBs) o c

private abbrev CopyPost (ctx : SimCtx) (r : LoopRef) (env : Env) (live : LiveMap) (done : DonePred) (st : RuntimeState) (sf : SanitizedFunc) (st' : RuntimeState) : Prop :=
  ∃ done' : DonePred, SimInv ctx r env live done' st' ∧ FuncPostDone ctx r live env sf.orig done done' ∧ st.heap.allocs.length ≤ st'.heap.allocs.length

section CopyFuncSec
variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
  {sf : SanitizedFunc} {copyOp : Option CopyOpId} {o : FuncOutput} {bd : BufferExpr} {inMBs : List MathBuf} {outMB0 : MathBuf}
local notation "CFCtx" p => CopyFuncCtx p ctx r env live done st sf copyOp o bd inMBs outMB0

private theorem CopyFuncCtx.hSfP {p : Bool} (C : CFCtx p) : SanFuncProps ctx.spec ctx.ap sf := ctx.ha.sanFuncs_props sf C.hFunc.1
private theorem CopyFuncCtx.zip_len {p : Bool} (C : CFCtx p) : (sf.orig.inputs.zip inMBs).length = sf.inputs.length := by
  rw [List.length_zip, C.hVal.1, Nat.min_self, C.hSfP.inputs_len]
private theorem CopyFuncCtx.zip_get {p : Bool} (C : CFCtx p) {k : Nat} (hk : k < sf.inputs.length) :
    ∃ mb, ctx.valMap sf.inputs[k].orig.buffer = some mb ∧ (sf.orig.inputs.zip inMBs)[k]? = some (sf.inputs[k].orig, mb) := by
  have hkO : k < sf.orig.inputs.length := by have := C.hSfP.inputs_len; omega
  have hOrig := (C.hSfP.inputProps k sf.inputs[k] sf.orig.inputs[k] (List.getElem?_eq_getElem hk) (List.getElem?_eq_getElem hkO)).orig_eq
  obtain ⟨mb, hvm, hmb⟩ := C.hVal.2.1 k sf.orig.inputs[k] (List.getElem?_eq_getElem hkO)
  refine ⟨mb, hOrig.symm ▸ hvm, ?_⟩
  rw [List.getElem?_eq_getElem (C.zip_len.symm ▸ hk), List.getElem_zip, Option.some.injEq]
  exact Prod.ext hOrig.symm (Option.some.inj ((List.getElem?_eq_getElem (C.hVal.1.symm ▸ hkO)).symm.trans hmb))
private theorem CopyFuncCtx.edge_spec {p : Bool} (C : CFCtx p) {curSt : RuntimeState}
    (hNotElimO : ctx.al.isEliminatedProducer o.buffer = false) {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    (hNotElimEdge : p = false → ∀ idx, sf.inputs[idx]? = some sinp → ctx.al.forest.isEliminatedEdge sf.orig.id idx = false)
    (hPaddedCurEq : p = true → curSt = st) {padSym? : Option Var}
    (hPadSpec : match padSym? with | none => p = false | some pv => p = true ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧ pv = padInp.orig.buffer)
    {dstBuf0 : BufferVal} {obR : BoxExpr} {eobR : List (Option Int × Option Int)}
    (hLkDst : env.lookupBuf o.buffer = some dstBuf0) (hObR : ctx.fp.curBoundsAt r o.buffer = some obR) (hEvObR : evalPureBox ctx.opEnv.exprFns env obR = .ok eobR)
    (hDstDom : ∀ c : Coord, dstBuf0.ContainsCoord c ↔ MathBuf.CoordInOptBox eobR c) (hDstProps : CopyDstProps ctx live o dstBuf0) (hCurFrame : CopyFrame st curSt dstBuf0) :
    StmtSpec ctx env curSt (emitCopyEdge ctx.al copyOp o sinp padSym?)
      (fun curSt' => CopyFrame st curSt' dstBuf0 ∧ ∀ (srcMB : MathBuf) (padMB? : Option MathBuf), ctx.valMap sinp.orig.buffer = some srcMB →
        (match padSym? with | none => padMB? = none | some pv => ∃ pm, ctx.valMap pv = some pm ∧ padMB? = some pm) →
        ∀ c : Coord, dstBuf0.ContainsCoord c →
          let ev := evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sinp.orig srcMB padMB? c
          match padSym? with
          | some _ => curSt'.heap.readBuf dstBuf0 c = ev
          | none => (∀ v, ev = some v → curSt'.heap.readBuf dstBuf0 c = some v) ∧ (ev = none → curSt'.heap.readBuf dstBuf0 c = curSt.heap.readBuf dstBuf0 c) ∧
              (o.buffer ∈ ctx.spec.outputs → ExtCoverHit ctx env o dstBuf0.rank sinp c → ev.isSome = true)) where
  sound := fun _ hEv => by
    have h := emitCopyEdge_step_sound C.hInv C.hLiveComp C.hFunc.1 C.hFunc.2.1 C.hFunc.2.2.1 C.hFunc.2.2.2.1 hNotElimO C.hPre hsinp hNotElimEdge
      hPaddedCurEq (padSym? := padSym?) (by cases padSym? <;> exact hPadSpec) hLkDst hObR hEvObR hDstDom hDstProps hCurFrame hEv
    refine ⟨⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1⟩, fun s q hs hq c hc => ?_⟩
    cases padSym? with | some _ => exact h.2.2.2.2.2.2 s q hs hq c hc | none => have hP := h.2.2.2.2.2.2 s q hs hq c hc; exact ⟨hP.1, hP.2.1, fun hO ⟨h1, h2, h3⟩ => hP.2.2 hO h1 h2 h3⟩
  complete := fun cctx => emitCopyEdge_step_complete cctx C.hInv C.hLiveComp C.hFunc.1 C.hFunc.2.1 C.hFunc.2.2.1 C.hFunc.2.2.2.1 hNotElimO C.hPre hsinp hNotElimEdge
    (padSym? := padSym?) (by cases padSym? <;> exact hPadSpec) hPaddedCurEq hLkDst hObR hEvObR hDstDom hDstProps
    ⟨hCurFrame.2.2.2.1, hCurFrame.2.2.2.2.1, fun id a₀ hbk hg => let ⟨a_c, hgC, _, _, _, hAl, _⟩ := hCurFrame.2.2.2.2.2 id a₀ hbk hg; ⟨a_c, hgC, hAl⟩⟩

private theorem CopyFuncCtx.outCanon (C : CFCtx false) (c : Coord) : outMB0.data c = outMB0.data (canonCoord bd.dims.length c) := by
  rw [C.hVal.2.2.2 c, C.hVal.2.2.2 (canonCoord bd.dims.length c)]; unfold evalCopyFuncAt; dsimp only
  suffices ∀ (zs : List (FuncInput × MathBuf)) (acc : Option Val), (∀ p ∈ zs, p.1 ∈ sf.orig.inputs) →
      zs.foldl (fun a (inp, mb) => match evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o inp mb none c with | some v => some v | none => a) acc =
      zs.foldl (fun a (inp, mb) => match evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o inp mb none (canonCoord bd.dims.length c) with | some v => some v | none => a) acc from
    this (sf.orig.inputs.zip inMBs) none fun p hp => (List.of_mem_zip hp).1
  intro zs; induction zs with | nil => intros; rfl | cons p _ ih =>
  intro acc hSub; obtain ⟨hOCL, hOSL, hUnsl⟩ := C.hInOutValid p.1 (hSub p List.mem_cons_self)
  simp only [List.foldl_cons, evalCopyInputAt_canonCoord hOCL hOSL hUnsl c]; exact ih _ fun q hq => hSub q (List.mem_cons_of_mem _ hq)

private theorem CopyFuncCtx.internal_read_none (C : CFCtx false) {bD : BufferExpr} {infoD : LiveBufInfo} {c : Coord}
    (hfbD : ctx.spec.findBuffer? o.buffer = some bD) (hIntD : IsInternalBuf ctx.spec bD) (hLvD : live bD.sym = some infoD) (hMutO : IsMutableRoot ctx o.buffer)
    (hc0 : infoD.curBuf.ContainsCoord c) (hValNone : CopyFold ctx.opEnv.exprFns ctx.rootEnv o (sf.orig.inputs.zip inMBs) c = none)
    (hNotFoldAliased : bD.sym ≠ infoD.rootSym → hasAnyFold ctx.fp infoD.rootSym = false) : st.heap.readBuf infoD.curBuf c = none := by
  have hbMD := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfbD; have hLPD := C.hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
  obtain ⟨hBkEq, hcFull, hMapEq⟩ := hLPD.hCurToFull c hc0; obtain ⟨hBkF, _, _⟩ := hLPD.hFullToRoot c hcFull
  rw [readBuf_view_eq st.heap hc0 (hBkEq.trans hBkF.symm) hcFull hMapEq]
  have hRootNotOut : infoD.rootSym ∉ ctx.spec.outputs := fun hInO => ctx.hal.extOut_tree_producers_total bD hbMD.1 hIntD.notOutput (hLPD.hRootSym ▸ hInO) sf.orig (hbMD.2 ▸ C.hFunc.2.2.2.2.2) copyOp C.hFunc.2.1
  have hStFolds : ∀ d fi, ctx.fp.dimFoldAt infoD.rootSym d = some fi → fi.loopRef = ctx.ap.resolved.storeAt infoD.rootSym := by
    by_cases hEqR : bD.sym = infoD.rootSym
    · rw [← hEqR]; intro d fi hDF; obtain ⟨_, _, hDFV⟩ := ctx.hf.dimFoldValid hbMD.1 hDF; by_contra hNe; exact hDFV.strict_not_unpadded_copy hNe sf.orig copyOp (hbMD.2 ▸ C.hFunc.2.2.2.2.2) C.hFunc.2.1
    · intro d fi hDF; exact absurd ((hasAnyFold_of_dimFoldAt hDF).symm.trans (hNotFoldAliased hEqR)) (by decide)
  rcases (hLPD.hValDone outMB0 (hbMD.2 ▸ C.hVal.2.2.1)).unfolded_cell hStFolds (hLPD.hRootSym ▸ hbMD.2 ▸ hMutO.1) hRootNotOut (hLPD.hRootSym ▸ hbMD.2 ▸ hMutO.2) c hcFull with hN | hEq
  · exact hN
  · rw [hEq, Option.some.inj (hfbD.symm.trans C.hFunc.2.2.2.2.1), ← C.outCanon c, C.hVal.2.2.2 c]; exact hValNone

private theorem CopyFuncCtx.padded_spec (C : CFCtx true) : StmtSpec ctx env st (emitFunc ctx.al sf) (CopyPost ctx r env live done st sf) := by
  have hNotElimO : ctx.al.isEliminatedProducer o.buffer = false := by unfold AliasedPipeline.isEliminatedProducer AliasedPipeline.spec; rw [ctx.ha.spec_eq, C.hFunc.2.2.2.2.2]; simp [AliasedPipeline.isEliminatedCopyFunc, C.hFunc.2.1]
  obtain ⟨dstBuf0, obR, eobR, hLkDst, hObR, hEvObR, hDstDom, hDstProps⟩ := C.hInv.lookupCopyDst C.hLiveComp C.hFunc.1 C.hFunc.2.2.1 C.hFunc.2.2.2.1 (ctx.copyOut_mut C.hSfP.orig_mem C.hFunc.2.2.1 C.hFunc.2.2.2.2.1 hNotElimO)
  obtain ⟨srcInp, padInp, _, hInpsEq, _, _⟩ := (C.hSfP.copyProps copyOp true C.hFunc.2.1).padded_inputs rfl
  rw [show emitFunc ctx.al sf = emitCopyEdge ctx.al copyOp o srcInp (some padInp.orig.buffer) by unfold emitFunc; simp [C.hFunc.2.1, C.hFunc.2.2.1, hInpsEq]]
  refine (C.edge_spec hNotElimO (by simp [hInpsEq]) (fun h => by cases h) (fun _ => rfl) (padSym? := some padInp.orig.buffer) ⟨rfl, padInp, hInpsEq, rfl⟩
    hLkDst hObR hEvObR hDstDom hDstProps (CopyFrame.refl st dstBuf0)).conseq fun st' ⟨hFr, hCellPost⟩ => ?_
  have hOrigLen : sf.orig.inputs.length = 2 := by have := C.hSfP.inputs_len; simp [hInpsEq] at this; omega
  have hMBLen2 : inMBs.length = 2 := by rw [C.hVal.1, hOrigLen]
  rcases hInO : sf.orig.inputs with _ | ⟨i0, _ | ⟨i1, _ | _⟩⟩ <;> try (simp [hInO] at hOrigLen; done)
  rcases hMBs : inMBs with _ | ⟨m0, _ | ⟨m1, _ | _⟩⟩ <;> try (simp [hMBs] at hMBLen2; done)
  have hEq0 := (C.hSfP.inputProps 0 srcInp i0 (by simp [hInpsEq]) (by simp [hInO])).orig_eq
  have hEq1 := (C.hSfP.inputProps 1 padInp i1 (by simp [hInpsEq]) (by simp [hInO])).orig_eq
  obtain ⟨srcMB, hSrcVM, hMB0⟩ := C.hVal.2.1 0 i0 (by simp [hInO]); obtain ⟨padMB, hPadVM, hMB1⟩ := C.hVal.2.1 1 i1 (by simp [hInO])
  rw [hMBs] at hMB0 hMB1; simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hMB0 hMB1; subst m0; subst m1
  refine C.hInv.afterCopyUpdate C.hLiveComp C.hFunc.1 C.hFunc.2.2.1 C.hFunc.2.2.2.1 hNotElimO hLkDst hObR hEvObR hDstDom ⟨hFr.1, hFr.2.1, hFr.2.2.1⟩ hFr.2.2.2 fun outMB hOutMB c hc0 => ?_
  rw [C.hVal.2.2.1, Option.some.injEq] at hOutMB; subst outMB; rw [C.hVal.2.2.2 c, hInO, hMBs]
  simpa [evalCopyFuncAt, hEq0, hEq1] using hCellPost srcMB (some padMB) (hEq0.symm ▸ hSrcVM) ⟨padMB, hEq1.symm ▸ hPadVM, rfl⟩ c hc0

private theorem CopyFuncCtx.allElim_spec (C : CFCtx false) (hElimProd : ctx.al.isEliminatedProducer o.buffer = true) :
    StmtSpec ctx env st (emitFunc ctx.al sf) (CopyPost ctx r env live done st sf) := by
  have hv := ctx.ha.resolved_valid
  have hAllElim : ∀ i < sf.inputs.length, ctx.al.forest.isEliminatedEdge sf.orig.id i = true := by
    unfold AliasedPipeline.isEliminatedProducer AliasedPipeline.spec AliasedPipeline.isEliminatedCopyFunc at hElimProd
    rw [ctx.ha.spec_eq, C.hFunc.2.2.2.2.2] at hElimProd; dsimp only at hElimProd; rw [C.hFunc.2.1] at hElimProd
    have := C.hSfP.inputs_len; intro i hi; exact List.all_eq_true.mp hElimProd i (List.mem_range.mpr (by omega))
  have hNil : ((sf.inputs.zipIdx).filterMap fun (sinp, idx) => if ctx.al.forest.isEliminatedEdge sf.orig.id idx then none else some (emitCopyEdge ctx.al copyOp o sinp none)) = [] :=
    List.filterMap_eq_nil_iff.mpr fun ⟨_, _⟩ hp => by
      obtain ⟨k, hkZ, hgkZ⟩ := List.getElem_of_mem hp; rw [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at hgkZ; rcases hgkZ with ⟨_, rfl⟩; simp [hAllElim k (by simpa using hkZ)]
  rw [show emitFunc ctx.al sf = .nop by unfold emitFunc; simp [C.hFunc.2.1, C.hFunc.2.2.1, hNil, Stmt.mkBlock]]; apply StmtSpec.nop
  by_cases hMutO : IsMutableRoot ctx o.buffer
  · obtain ⟨dstBuf0, obR, eobR, hLkDst, hObR, hEvObR, hDstDom, hDstProps⟩ := C.hInv.lookupCopyDst C.hLiveComp C.hFunc.1 C.hFunc.2.2.1 C.hFunc.2.2.2.1 hMutO
    have hMatchAt : ∀ c, dstBuf0.ContainsCoord c → st.heap.readBuf dstBuf0 c = outMB0.data c := fun c hc0 => by
      rw [C.hVal.2.2.2 c]; change st.heap.readBuf dstBuf0 c = CopyFold ctx.opEnv.exprFns ctx.rootEnv o (sf.orig.inputs.zip inMBs) c
      by_cases hAnyHit : ∃ (idx : Nat) (sinp : SanitizedFuncInput) (eOC : List (Option Int × Option Int)),
          sf.inputs[idx]? = some sinp ∧ SliceHit ctx.opEnv.exprFns env sinp.outputSlice c = true ∧ evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok eOC ∧ MathBuf.CoordInOptBox eOC c
      · obtain ⟨idx, sinp, eOC, hSinpAt, hSlH, hEvOC, hcOC⟩ := hAnyHit; have hIdxLtI := (List.getElem?_eq_some_iff.mp hSinpAt).1
        have hEqS : sf.inputs[idx] = sinp := Option.some.inj ((List.getElem?_eq_getElem hIdxLtI).symm.trans hSinpAt); subst sinp
        obtain ⟨srcMB, hSrcVM, hZipAt⟩ := C.zip_get hIdxLtI
        obtain ⟨hRdEdge, hOtherNone⟩ := eliminatedEdge_matches_heap C.hInv C.hLiveComp C.hFunc.1 C.hFunc.2.1 C.hFunc.2.2.1 C.hFunc.2.2.2.1 hMutO C.hPre hSinpAt (hAllElim idx hIdxLtI) hObR hEvObR hDstDom hDstProps hSrcVM hc0 hSlH hEvOC hcOC
        rw [copyFold_eq_at_idx hZipAt fun j p hne hj => by
          have hjI : j < sf.inputs.length := C.zip_len ▸ (List.getElem?_eq_some_iff.mp hj).1
          obtain ⟨mb, _, hz⟩ := C.zip_get hjI; rw [hz, Option.some.injEq] at hj; subst p
          exact hOtherNone j sf.inputs[j] mb hne (List.getElem?_eq_getElem hjI)]
        exact hRdEdge
      · have hValNone : CopyFold ctx.opEnv.exprFns ctx.rootEnv o (sf.orig.inputs.zip inMBs) c = none := copyFold_foldl_none fun p hp => by
          obtain ⟨k, hkZ, hgkZ⟩ := List.getElem_of_mem hp; have hkI : k < sf.inputs.length := C.zip_len ▸ hkZ
          obtain ⟨mb, _, hz⟩ := C.zip_get hkI; rw [List.getElem?_eq_getElem hkZ, hgkZ, Option.some.injEq] at hz; rw [hz]
          rw [← evalCopyInputAt_san_eq ctx.ha ctx.hSan C.hInv.hAg0 C.hFunc.1 C.hFunc.2.1 (List.getElem_mem hkI) (by simp [C.hFunc.2.2.1]) (C.hInv.eliminatedEdge_sliceOk C.hLiveComp C.hFunc.1 C.hFunc.2.2.2.1 (List.getElem?_eq_getElem hkI) (hAllElim k hkI)) mb none c]
          exact evalCopyInputAt_eq_none_of_miss fun ⟨h1, eOC, h2, h3⟩ => hAnyHit ⟨k, sf.inputs[k], eOC, List.getElem?_eq_getElem hkI, h1, h2, h3⟩
        rw [hValNone]
        rcases hDstProps with ⟨j, ob0, hj, hob0, _, _, hContP, _⟩ | ⟨bD, infoD, hfbD, hIntD, hLvD, rfl⟩
        · exfalso; obtain ⟨sinp, hMem, hSl', hOC', _⟩ := classifyExtOutputCopy_cover_edge C.hInv C.hFunc.1 C.hFunc.2.1 C.hFunc.2.2.1 hj hob0 (hContP c hc0).2.1
          obtain ⟨idx, hIdx, hGet⟩ := List.getElem_of_mem hMem; obtain ⟨eOC, hEvOC, hcOC⟩ := cropMatch_iff.mp hOC'
          exact hAnyHit ⟨idx, sinp, eOC, by rw [List.getElem?_eq_getElem hIdx, hGet], hSl', hEvOC, hcOC⟩
        · refine C.internal_read_none hfbD hIntD hLvD hMutO hc0 hValNone fun hEqR => ?_
          cases hHasF : hasAnyFold ctx.fp infoD.rootSym with | false => rfl | true =>
          exfalso; have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD; have hLPD := C.hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
          cases hP : ctx.al.forest.parentOf? bD.sym with
          | none => exact hEqR ((findRoot_of_parentOf?_none hP).symm.trans hLPD.hRootSym.symm)
          | some pr =>
            have hMemP := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hP
            obtain ⟨_, _, sfP, sinpP, oP, _, _, hSfP', hOutsP, hSinpAtP, epP⟩ := (ctx.hal.edges_valid bD.sym pr.1 pr.2 hMemP).unpack
            have hSameR : ctx.al.forest.findRoot pr.1 = infoD.rootSym := (ctx.hal.acyclic bD.sym pr.1 pr.2 hMemP).2.symm.trans hLPD.hRootSym.symm
            obtain ⟨rn, hRnF, hRnNI, hRnNC⟩ := ctx.mutRootNode (by rw [IsMutableRoot, hSameR, hLPD.hRootSym, hbMD.2]; exact hMutO) (hSameR.symm ▸ hLPD.root_has_buf)
            have hFwdT := (epP.mutRootProps rn hRnF hRnNI hRnNC).foldOrSlide_forward (Or.inl (by rw [hSameR]; unfold hasAnyFoldOrSlide; unfold hasAnyFold at hHasF; cases hbf : ctx.fp.findBufFold? infoD.rootSym <;> simp_all))
            have hProdP : ctx.spec.findProducer? bD.sym = some sfP.orig := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨(ctx.ha.sanFuncs_props sfP (List.mem_of_find?_eq_some hSfP')).orig_mem, oP, by simp [hOutsP], epP.fwd_out_buf hFwdT⟩
            have : sfP = sf := findSanFunc?_eq_of_mem ctx.ha C.hFunc.1 (by rw [← congrArg Func.id (Option.some.inj (hProdP.symm.trans (hbMD.2 ▸ C.hFunc.2.2.2.2.2))), beq_iff_eq.mp (List.find?_some (p := fun x : SanitizedFunc => x.orig.id == pr.2.copyFunc) hSfP')]; exact hSfP')
            subst sfP; obtain ⟨eOC, hEvOC, hAllOC⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := env) (epP.fwd_unconstrainedCrop hFwdT)
            exact hAnyHit ⟨pr.2.inputIdx, sinpP, eOC, hSinpAtP, sliceHit_of_all_none (epP.fwd_noSlice hFwdT), hEvOC, hAllOC c⟩
    refine ⟨fun v c => done v c ∨ (o.buffer = v ∧ MathBuf.CoordInOptBox eobR c), { C.hInv with hExtOut := ?_, hLiveProps := ?_ },
      { preserved := { nonLive := fun _ _ _ => Or.inl, unfoldedOrOutside := fun _ _ _ _ _ _ => Or.inl, rootDisjointSlot := fun _ _ _ _ _ _ h _ => Or.inl h }
        untouched := fun _ _ _ => Or.inl, outputs_done := fun o' ho' _ => by rw [C.hFunc.2.2.1, List.mem_singleton] at ho'; subst o'; exact ⟨obR, eobR, hObR, hEvObR, fun _ hc => Or.inr ⟨rfl, hc⟩⟩ }, Nat.le_refl _⟩
    · intro j v ob0 hj hob0; obtain ⟨curOb, hEO⟩ := C.hInv.hExtOut j v ob0 hj hob0
      refine ⟨curOb, { hEO with done_ok := fun mb hmb c hcOb0 hD' => ?_ }⟩
      rcases hD' with hOld | ⟨rfl, hcE⟩; · exact hEO.done_ok mb hmb c hcOb0 hOld
      · rw [hEO.env_lookup, Option.some.injEq] at hLkDst; subst dstBuf0; rw [C.hVal.2.2.1, Option.some.injEq] at hmb; subst mb
        have hcCur := (hDstDom c).mpr hcE; obtain ⟨hBkEq, _, hMapEq⟩ := hEO.toBase c hcCur
        exact ⟨(readBuf_view_eq st.heap hcCur hBkEq hcOb0 hMapEq).symm.trans (hMatchAt c hcCur), ctx.hOutRank j o.buffer bd ob0 hj C.hFunc.2.2.2.2.1 hob0 ▸ C.outCanon c⟩
    · intro b info hfb hLv; have hLP := C.hInv.hLiveProps b info hfb hLv
      refine { hLP with hValDone := fun mb hmb => { hLP.hValDone mb hmb with done_cell := fun c hcFull hD' => ?_ } }
      rcases hD' with hOld | ⟨hoB, hcE⟩; · exact (hLP.hValDone mb hmb).done_cell c hcFull hOld
      · rw [hoB, hLP.hEnvCur, Option.some.injEq] at hLkDst; subst dstBuf0; have hO := C.hVal.2.2.1; rw [hoB, hmb, Option.some.injEq] at hO; subst mb
        have hcCur := (hDstDom c).mpr hcE; obtain ⟨hBkC, _, hMapC⟩ := hLP.hCurToFull c hcCur; obtain ⟨hBkF, _, _⟩ := hLP.hFullToRoot c hcFull
        exact ⟨(readBuf_view_eq st.heap hcCur (hBkC.trans hBkF.symm) hcFull hMapC).symm.trans (hMatchAt c hcCur), Option.some.inj ((hoB ▸ hfb).symm.trans C.hFunc.2.2.2.2.1) ▸ C.outCanon c⟩
  · exact ⟨done, C.hInv, { preserved := DonePreserved.refl ctx r live done, untouched := fun _ _ _ h => h, outputs_done := fun o' ho' hM => by rw [C.hFunc.2.2.1, List.mem_singleton] at ho'; subst o'; exact absurd hM hMutO }, Nat.le_refl _⟩

private theorem CopyFuncCtx.unpadded_spec (C : CFCtx false) (hNotElimO : ctx.al.isEliminatedProducer o.buffer = false) :
    StmtSpec ctx env st (emitFunc ctx.al sf) (CopyPost ctx r env live done st sf) := by
  have hMutO := ctx.copyOut_mut C.hSfP.orig_mem C.hFunc.2.2.1 C.hFunc.2.2.2.2.1 hNotElimO
  obtain ⟨dstBuf0, obR, eobR, hLkDst, hObR, hEvObR, hDstDom, hDstProps⟩ := C.hInv.lookupCopyDst C.hLiveComp C.hFunc.1 C.hFunc.2.2.1 C.hFunc.2.2.2.1 hMutO
  let fEdge := fun (sinp : SanitizedFuncInput) (idx : Nat) => if ctx.al.forest.isEliminatedEdge sf.orig.id idx then none else some (emitCopyEdge ctx.al copyOp o sinp none)
  let Inv : List SanitizedFuncInput → RuntimeState → Prop := fun pref curSt =>
    CopyFrame st curSt dstBuf0 ∧ ∀ c, dstBuf0.ContainsCoord c →
      let acc := CopyFold ctx.opEnv.exprFns ctx.rootEnv o ((sf.orig.inputs.zip inMBs).take pref.length) c
      (∀ v, acc = some v → curSt.heap.readBuf dstBuf0 c = some v) ∧ (acc = none → curSt.heap.readBuf dstBuf0 c = st.heap.readBuf dstBuf0 c) ∧
      (o.buffer ∈ ctx.spec.outputs → (∃ sinp ∈ pref, ExtCoverHit ctx env o dstBuf0.rank sinp c) → acc = none → curSt.heap.readBuf dstBuf0 c = none)
  rw [show emitFunc ctx.al sf = Stmt.mkBlock ((sf.inputs.zipIdx).filterMap fun (sinp, idx) => fEdge sinp idx) by unfold emitFunc; simp [C.hFunc.2.1, C.hFunc.2.2.1, fEdge]]
  refine (stmtSpec_filterMapZip sf.inputs fEdge Inv (fun pref sinp rest curSt hSplit ⟨hFr, hAcc⟩ => ?_)
    ⟨CopyFrame.refl st dstBuf0, fun _ _ => ⟨fun _ h => by simp [CopyFold] at h, fun _ => rfl, fun _ ⟨_, h, _⟩ _ => by simp at h⟩⟩).conseq fun st' ⟨hFrAll, hAccAll⟩ => ?_
  · have hIdxLtI : pref.length < sf.inputs.length := by rw [hSplit]; simp
    have hGetI : sf.inputs[pref.length]? = some sinp := by rw [hSplit, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]; rfl
    have hEqS : sf.inputs[pref.length] = sinp := Option.some.inj ((List.getElem?_eq_getElem hIdxLtI).symm.trans hGetI); subst sinp
    obtain ⟨srcMB, hSrcVM, hZipAt⟩ := C.zip_get hIdxLtI
    have hTakeSucc : (sf.orig.inputs.zip inMBs).take (pref ++ [sf.inputs[pref.length]]).length = (sf.orig.inputs.zip inMBs).take pref.length ++ [(sf.inputs[pref.length].orig, srcMB)] := by
      rw [List.length_append, List.length_singleton, List.take_add_one, hZipAt]; rfl
    dsimp only [fEdge]; cases hEl : ctx.al.forest.isEliminatedEdge sf.orig.id pref.length with
    | true =>
      simp only [↓reduceIte]; refine ⟨hFr, fun c hc0 => ?_⟩
      dsimp only [CopyFold]; rw [hTakeSucc, List.foldl_append, List.foldl_cons, List.foldl_nil]; obtain ⟨hPrevSome, hPrevNone, hPrevCov⟩ := hAcc c hc0
      by_cases hHitCur : SliceHit ctx.opEnv.exprFns env sf.inputs[pref.length].outputSlice c = true ∧ ∃ eOC, evalPureBox ctx.opEnv.exprFns env sf.inputs[pref.length].outputCrop = .ok eOC ∧ MathBuf.CoordInOptBox eOC c
      · obtain ⟨hSlH, eOC, hEvOC, hcOC⟩ := hHitCur
        obtain ⟨hRdEdge, hOtherNone⟩ := eliminatedEdge_matches_heap C.hInv C.hLiveComp C.hFunc.1 C.hFunc.2.1 C.hFunc.2.2.1 C.hFunc.2.2.2.1 hMutO C.hPre hGetI hEl hObR hEvObR hDstDom hDstProps hSrcVM hc0 hSlH hEvOC hcOC
        have hAccPrefNone : CopyFold ctx.opEnv.exprFns ctx.rootEnv o ((sf.orig.inputs.zip inMBs).take pref.length) c = none := copyFold_foldl_none fun p hp => by
          obtain ⟨n, hnT, hgnT⟩ := List.getElem_of_mem hp; have hnP : n < pref.length := by simp at hnT; omega
          obtain ⟨mb, _, hz⟩ := C.zip_get (by omega : n < sf.inputs.length)
          rw [List.getElem_take] at hgnT; rw [List.getElem?_eq_getElem (by rw [C.zip_len]; omega), hgnT, Option.some.injEq] at hz; rw [hz]
          exact hOtherNone n sf.inputs[n] mb (by omega) (List.getElem?_eq_getElem (by omega))
        have hCurEqSt := hPrevNone hAccPrefNone; unfold CopyFold at hAccPrefNone; rw [hAccPrefNone]
        cases hEvNow : evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sf.inputs[pref.length].orig srcMB none c with
        | some v => exact ⟨fun _ hv' => (by simp at hv'; subst hv'; exact hCurEqSt.trans (hRdEdge.trans hEvNow)), fun h => by simp at h, fun _ _ h => by simp at h⟩
        | none => exact ⟨fun _ h => by simp at h, fun _ => hCurEqSt, fun _ _ _ => hCurEqSt.trans (hRdEdge.trans hEvNow)⟩
      · have hEvNow : evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sf.inputs[pref.length].orig srcMB none c = none := by
          rw [← evalCopyInputAt_san_eq ctx.ha ctx.hSan C.hInv.hAg0 C.hFunc.1 C.hFunc.2.1 (List.getElem_mem hIdxLtI) (by simp [C.hFunc.2.2.1]) (C.hInv.eliminatedEdge_sliceOk C.hLiveComp C.hFunc.1 C.hFunc.2.2.2.1 hGetI hEl) srcMB none c]
          exact evalCopyInputAt_eq_none_of_miss hHitCur
        rw [hEvNow]; refine ⟨hPrevSome, hPrevNone, fun hExtO ⟨sinp', hMem', hSl', hOC', hImp'⟩ hN => ?_⟩
        rcases List.mem_append.mp hMem' with hInP | hEqS
        · exact hPrevCov hExtO ⟨sinp', hInP, hSl', hOC', hImp'⟩ hN
        · rw [List.mem_singleton] at hEqS; subst sinp'; exact absurd ⟨hSl', cropMatch_iff.mp hOC'⟩ hHitCur
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      have hNotElimEdge : false = false → ∀ i, sf.inputs[i]? = some sf.inputs[pref.length] → ctx.al.forest.isEliminatedEdge sf.orig.id i = false := fun _ i hi => by
        cases hElI : ctx.al.forest.isEliminatedEdge sf.orig.id i with | false => rfl | true =>
        exfalso; have hDisjT := ctx.hal.trees_call_pad_disjoint sf.orig C.hSfP.orig_mem; rw [C.hFunc.2.1] at hDisjT
        have hIdxLtO : pref.length < sf.orig.inputs.length := by have := C.hSfP.inputs_len; omega
        have hRootNe := hDisjT o C.hFunc.2.2.1 pref.length sf.inputs[pref.length].orig ((C.hSfP.inputProps pref.length sf.inputs[pref.length] sf.orig.inputs[pref.length] hGetI (List.getElem?_eq_getElem hIdxLtO)).orig_eq ▸ List.getElem?_eq_getElem hIdxLtO) hEl
        obtain ⟨cI, pI, trI, _, _, oI, hMI, _, _, _, _, _, hOutsI, epI⟩ := eliminatedEdge_unpack C.hFunc.1 hi hElI
        rw [C.hFunc.2.2.1, List.cons.injEq] at hOutsI; rcases hOutsI with ⟨rfl, _⟩; have hSame := (ctx.hal.acyclic cI pI trI hMI).2
        cases hF : trI.isForward with | true => exact hRootNe (by rw [epI.fwd_sinp_buf hF, epI.fwd_out_buf hF]; exact hSame.symm) | false => exact hRootNe (by rw [epI.bwd_sinp_buf hF, epI.bwd_out_buf hF]; exact hSame)
      refine (C.edge_spec hNotElimO (List.getElem_mem hIdxLtI) hNotElimEdge (fun h => by cases h) (padSym? := none) rfl hLkDst hObR hEvObR hDstDom hDstProps hFr).conseq fun curSt₁ ⟨hFr1, hStepPost⟩ => ⟨hFr1, fun c hc0 => ?_⟩
      dsimp only [CopyFold]; rw [hTakeSucc, List.foldl_append, List.foldl_cons, List.foldl_nil]
      obtain ⟨hPrevSome, hPrevNone, hPrevCov⟩ := hAcc c hc0; obtain ⟨hNowSome, hNowNone, hNowCov⟩ := hStepPost srcMB none hSrcVM rfl c hc0
      cases hEvNow : evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sf.inputs[pref.length].orig srcMB none c with
      | some v => exact ⟨fun _ hv' => by simp only [Option.some.injEq] at hv'; exact hv' ▸ hNowSome v hEvNow, fun h => by simp at h, fun _ _ h => by simp at h⟩
      | none =>
        refine ⟨fun v hv => (hNowNone hEvNow).trans (hPrevSome v hv), fun hN => (hNowNone hEvNow).trans (hPrevNone hN), fun hExtO ⟨sinp', hMem', hCov'⟩ hN => ?_⟩
        rcases List.mem_append.mp hMem' with hInP | hEqS
        · exact (hNowNone hEvNow).trans (hPrevCov hExtO ⟨sinp', hInP, hCov'⟩ hN)
        · rw [List.mem_singleton] at hEqS; subst sinp'; have := hNowCov hExtO hCov'; rw [hEvNow] at this; cases this
  · have hTakeAll : (sf.orig.inputs.zip inMBs).take sf.inputs.length = sf.orig.inputs.zip inMBs := by rw [← C.zip_len, List.take_length]
    refine C.hInv.afterCopyUpdate C.hLiveComp C.hFunc.1 C.hFunc.2.2.1 C.hFunc.2.2.2.1 hNotElimO hLkDst hObR hEvObR hDstDom ⟨hFrAll.1, hFrAll.2.1, hFrAll.2.2.1⟩ hFrAll.2.2.2 fun outMB hOutMB c hc0 => ?_
    rw [C.hVal.2.2.1, Option.some.injEq] at hOutMB; subst outMB; obtain ⟨hSome, hNone, hCov⟩ := by simpa only [hTakeAll] using hAccAll c hc0
    rw [C.hVal.2.2.2 c]; change st'.heap.readBuf dstBuf0 c = CopyFold ctx.opEnv.exprFns ctx.rootEnv o (sf.orig.inputs.zip inMBs) c
    cases hVal : CopyFold ctx.opEnv.exprFns ctx.rootEnv o (sf.orig.inputs.zip inMBs) c with
    | some v => exact hSome v hVal
    | none =>
      rcases hDstProps with ⟨j, ob0, hj, hob0, hRk, _, hContP, _⟩ | ⟨bD, infoD, hfbD, hIntD, hLvD, rfl⟩
      · obtain ⟨sinp, hMem, hSl', hOC', hImp'⟩ := classifyExtOutputCopy_cover_edge C.hInv C.hFunc.1 C.hFunc.2.1 C.hFunc.2.2.1 hj hob0 (hContP c hc0).2.1
        exact hCov (List.mem_of_getElem? hj) ⟨sinp, hMem, hSl', hOC', hRk ▸ hImp'⟩ hVal
      · rw [hNone hVal]; refine C.internal_read_none hfbD hIntD hLvD hMutO hc0 hVal fun hEqR => ?_
        have hbMD := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfbD; have hLPD := C.hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
        cases hP : ctx.al.forest.parentOf? bD.sym with
        | none => exact absurd ((findRoot_of_parentOf?_none hP).symm.trans hLPD.hRootSym.symm) hEqR
        | some _ => exact hLPD.hRootSym ▸ ctx.root_unfolded_of_aliased_not_elim hIntD hP (hbMD.2 ▸ hNotElimO)
end CopyFuncSec

/-- **Combined soundness and (under `CompleteCtx`) completeness specification of `emitFunc` for `.copy`**. -/
theorem emitCopy_spec {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig) :
    StmtSpec ctx env st (emitFunc ctx.al sf)
      (fun st' => ∃ done' : DonePred,
        SimInv ctx r env live done' st' ∧
        FuncPostDone ctx r live env sf.orig done done' ∧
        st.heap.allocs.length ≤ st'.heap.allocs.length) := by
  have hv := ctx.ha.resolved_valid; have hfMem := (ctx.ha.sanFuncs_props sf hsf).orig_mem
  have hOutLen := (hv.copy_struct sf.orig hfMem copyOp isPadded hk).1
  rcases hOuts : sf.orig.outputs with _ | ⟨o, _ | _⟩ <;> try (simp [hOuts] at hOutLen; done)
  obtain ⟨bd, hfbd, _, _, _, hInOutValid⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [hOuts])
  have hProdO : ctx.spec.findProducer? o.buffer = some sf.orig := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, by simp [hOuts], rfl⟩
  obtain ⟨inMBs, hInMBLen, hInMBGet, hOutFunc⟩ := ctx.hValMap.2.2 sf.orig hfMem; rw [hk] at hOutFunc
  obtain ⟨outMB0, hOutMB0, hOutData0⟩ := hOutFunc o (by simp [hOuts])
  let C : CopyFuncCtx isPadded ctx r env live done st sf copyOp o bd inMBs outMB0 :=
    ⟨hInv, hLiveComp, hPre, ⟨hsf, hk, hOuts, hComp, hfbd, hProdO⟩, hInOutValid, ⟨hInMBLen, hInMBGet, hOutMB0, hOutData0⟩⟩
  cases isPadded with
  | true => exact C.padded_spec
  | false => cases hElim : ctx.al.isEliminatedProducer o.buffer with | true => exact C.allElim_spec hElim | false => exact C.unpadded_spec hElim

/-- **Soundness of `emitFunc` for `.copy` (padded, unpadded, multi-input, partially/fully eliminated)**. -/
theorem emitCopy_sound {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st st' : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig)
    (hEval : EvalStmt ctx.rtEnv env st (emitFunc ctx.al sf) (.ok st')) :
    ∃ done' : DonePred,
      SimInv ctx r env live done' st' ∧
      FuncPostDone ctx r live env sf.orig done done' ∧
      st.heap.allocs.length ≤ st'.heap.allocs.length :=
  (emitCopy_spec hInv hLiveComp hsf hk hComp hPre).sound st' hEval

/-- **Completeness / Progress of `emitFunc` for `.copy`** (producing `EvalStmtValid` for `aliasInPlace`). -/
theorem emitCopy_complete {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig) :
    ∃ st' : RuntimeState, EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env st (emitFunc ctx.al sf) (.ok st') :=
  (emitCopy_spec hInv hLiveComp hsf hk hComp hPre).complete cctx

/-- **Combined soundness and (under `CompleteCtx`) completeness specification of `emitFunc`** (dispatches `.call` and `.copy`). -/
theorem emitFunc_spec {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig) :
    StmtSpec ctx env st (emitFunc ctx.al sf)
      (fun st' => ∃ done' : DonePred,
        SimInv ctx r env live done' st' ∧
        FuncPostDone ctx r live env sf.orig done done' ∧
        st.heap.allocs.length ≤ st'.heap.allocs.length) := by
  cases hk : sf.orig.kind with
  | call _ _ _ => exact emitCall_spec hInv hLiveComp hsf hk hComp hPre
  | copy _ _ => exact emitCopy_spec hInv hLiveComp hsf hk hComp hPre

/-- **Unified Soundness of `emitFunc`** (dispatches `.call` and `.copy`). -/
theorem emitFunc_sound {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st st' : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig)
    (hEval : EvalStmt ctx.rtEnv env st (emitFunc ctx.al sf) (.ok st')) :
    ∃ done' : DonePred,
      SimInv ctx r env live done' st' ∧
      FuncPostDone ctx r live env sf.orig done done' ∧
      st.heap.allocs.length ≤ st'.heap.allocs.length :=
  (emitFunc_spec hInv hLiveComp hsf hComp hPre).sound st' hEval

/-- **Unified Completeness / Progress of `emitFunc`** (dispatches `.call` and `.copy`, returning `EvalStmtValid`). -/
theorem emitFunc_complete {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig) :
    ∃ st' : RuntimeState, EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env st (emitFunc ctx.al sf) (.ok st') :=
  (emitFunc_spec hInv hLiveComp hsf hComp hPre).complete cctx

end Slinky.Builder
