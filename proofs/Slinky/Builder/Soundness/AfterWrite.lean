/-
Call input/output evaluation and unified SimInv.afterWrite.
-/

module

public import Slinky.Builder.Soundness.RootExtCover
public import Slinky.Builder.Soundness.StmtSpec

@[expose] public section

namespace Slinky.Builder

/-! ### Shared Output-Classification & Heap-Read Helpers -/

private abbrev OptBox := List (Option Int × Option Int)
private abbrev LiveCompAt (ctx : SimCtx) (r : LoopRef) (live : LiveMap) : Prop :=
  ∀ b, IsInternalBuf ctx.spec b → ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true
private abbrev OutCls (ctx : SimCtx) (r : LoopRef) (env : Env) (live : LiveMap) (done : DonePred)
    (st : RuntimeState) (f : Func) (o : FuncOutput) (ob : BufferVal) : Prop :=
  (∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some o.buffer ∧ ctx.outBufs[j]? = some ob0 ∧
      ExtOutValid ctx r env done st o.buffer ob0 ob) ∨
  (∃ (b : BufferExpr) (info : LiveBufInfo), ctx.spec.findBuffer? o.buffer = some b ∧ b.sym = o.buffer ∧
      IsInternalBuf ctx.spec b ∧ ctx.spec.findProducer? b.sym = some f ∧ live b.sym = some info ∧ ob = info.curBuf)
private abbrev InCls (ctx : SimCtx) (live : LiveMap) (v : Var) (ib : BufferVal) : Prop :=
  (∃ k : Nat, ctx.spec.inputs[k]? = some v ∧ ctx.inBufs[k]? = some ib) ∨
  (∃ b cb, ctx.spec.findBuffer? v = some b ∧ b.constant = some cb ∧ ib = BufferVal.ofConst cb) ∨
  (∃ b info, ctx.spec.findBuffer? v = some b ∧ IsInternalBuf ctx.spec b ∧ live b.sym = some info ∧ ib = info.fullBuf)
private abbrev EvBoxes (ctx : SimCtx) (env : Env) (outBoxesR : List BoxExpr) (eOutBoxesR : List OptBox) : Prop :=
  ∀ (k : Nat) (ob : BoxExpr) (eob : OptBox), outBoxesR[k]? = some ob → eOutBoxesR[k]? = some eob → evalPureBox ctx.opEnv.exprFns env ob = .ok eob
private abbrev OutDom (f : Func) (outBufs : List BufferVal) (eOutBoxesR : List OptBox) : Prop :=
  ∀ (k : Nat) (o : FuncOutput) (curB : BufferVal) (eob : OptBox), f.outputs[k]? = some o → outBufs[k]? = some curB → eOutBoxesR[k]? = some eob →
    ∀ c : Coord, curB.ContainsCoord c ↔ MathBuf.CoordInOptBox eob c

private theorem ofFn_getElem?_eq_some {α : Type} {n : Nat} {g : Fin n → α} {k : Nat} {a : α}
    (h : (List.ofFn g)[k]? = some a) : ∃ hk : k < n, a = g ⟨k, hk⟩ := by
  simp only [List.getElem?_ofFn] at h; split at h; · exact ⟨‹_›, (Option.some.inj h).symm⟩
  · cases h
private theorem mem_filterMap_allocId? {bs : List BufferVal} {id : AllocId}
    (h : id ∈ bs.filterMap BufferVal.allocId?) : ∃ b ∈ bs, b.backing = .alloc id := by
  obtain ⟨b, hb, hid⟩ := List.mem_filterMap.mp h
  cases hbk : b.backing <;> simp [BufferVal.allocId?, BufBacking.allocId?, hbk] at hid; exact ⟨b, hb, by simp [hbk, hid]⟩
private theorem nonEmpty_of_contains {b : BufferVal} (hNb : NonBroadcast b) {c : Coord} (hc : b.ContainsCoord c) : b.isEmpty = false := by
  cases hE : b.isEmpty with | false => rfl | true => exact absurd hc ((isEmpty_iff_no_coord hNb).mp hE c)
private theorem coord_eq_of_len_getD {c₁ c₂ : Coord} (hl : c₁.length = c₂.length) (h : ∀ d < c₂.length, c₁.getD d 0 = c₂.getD d 0) : c₁ = c₂ := by
  apply List.ext_getElem hl; intro d hd1 hd2; simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd1, List.getElem?_eq_getElem hd2] using h d hd2
private theorem canonCoord_eq_of_getD {r₁ r₂ : Nat} {c₁ c₂ : Coord} (hr : r₁ = r₂) (h : ∀ d < r₂, c₁.getD d 0 = c₂.getD d 0) :
    canonCoord r₁ c₁ = canonCoord r₂ c₂ := by
  subst hr; apply List.ext_getElem <;> simp [canonCoord]; exact fun d hd => h d hd

private theorem readBuf_eq_of_same_slot {h : Heap} {b₁ b₂ : BufferVal} {c₁ c₂ : Coord} {id : AllocId} {a : Alloc}
    (hc₁ : b₁.ContainsCoord c₁) (hc₂ : b₂.ContainsCoord c₂) (hbk₁ : b₁.backing = .alloc id) (hbk₂ : b₂.backing = .alloc id)
    (hg : h.get? id = some a) (hFold : foldCoord a.dims (b₁.toAllocCoord c₁) = foldCoord a.dims (b₂.toAllocCoord c₂)) :
    h.readBuf b₁ c₁ = h.readBuf b₂ c₂ := by
  simp only [Heap.readBuf, (containsCoord_iff b₁ c₁).mpr hc₁, (containsCoord_iff b₂ c₂).mpr hc₂,
    hbk₁, hbk₂, hg, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  cases a.alive <;> simp [Alloc.read, hFold]

private theorem readBuf_eq_of_heapWrittenFrame_not_hit {outBufs : List BufferVal} {h₀ h₁ : Heap}
    (hWF : HeapWrittenFrame outBufs h₀ h₁) {b : BufferVal} {c : Coord} {id : AllocId} {a₀ : Alloc}
    (hc : b.ContainsCoord c) (hbk : b.backing = .alloc id) (hg₀ : h₀.get? id = some a₀)
    (hNotHit : ¬ CellInWrittenRegion outBufs id a₀.dims (foldCoord a₀.dims (b.toAllocCoord c))) :
    h₁.readBuf b c = h₀.readBuf b c := by
  simp only [Heap.readBuf, (containsCoord_iff b c).mpr hc, hbk, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hg₀]
  by_cases hInM : id ∈ outBufs.filterMap BufferVal.allocId?
  · obtain ⟨obM, hobM, hbkM⟩ := mem_filterMap_allocId? hInM
    obtain ⟨a₁, hg₁, hD₁, _, _, hAl₁, hC₁⟩ := hWF.alloc_upd obM id a₀ hobM hbkM hg₀
    simp only [hg₁, hAl₁]; cases a₀.alive with | false => rfl | true => simp only [Alloc.read, hD₁]; exact hC₁ _ hNotHit
  · simp [hWF.sameOutside id a₀ hInM hg₀]

private theorem SimCtx.extOut_unaliased (ctx : SimCtx) {v : Var} (hvOut : v ∈ ctx.spec.outputs) : ctx.al.forest.parentOf? v = none := by
  cases hP : ctx.al.forest.parentOf? v with
  | none => rfl
  | some pr =>
    obtain ⟨ch, _, _, _, _, hChF, _, _, _, _, ep⟩ := (ctx.hal.edges_valid v pr.1 pr.2 ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hP)).unpack
    have hOutT := (findNode?_basic ctx.hf hChF).isOutput_eq; rw [ep.child_notOutput, decide_eq_true_eq.mpr hvOut] at hOutT; cases hOutT

private theorem SimCtx.not_fwdPad_of_extOut_root (ctx : SimCtx) {v vOut : Var}
    (hRoot : ctx.al.forest.findRoot v = vOut) (hvOut : vOut ∈ ctx.spec.outputs) :
    ∀ p tr, ctx.al.forest.parentOf? v = some (p, tr) → ¬ (tr.isForward = true ∧ tr.isPadded = true) := by
  intro p tr hPar ⟨hFwdT, hPadT⟩; have hMem := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hPar
  obtain ⟨_, pa, _, _, _, _, hPaF, _, _, _, ep⟩ := (ctx.hal.edges_valid v p tr hMem).unpack
  have hPadP := ep.paddedProps hPadT; have hOutT := (findNode?_basic ctx.hf hPaF).isOutput_eq
  have hPEq : p = vOut := by rw [← hRoot, (ctx.hal.acyclic v p tr hMem).2, findRoot_of_parentOf?_none (hPadP.fwd_parentUnaliased hFwdT)]
  rw [hPEq, hPadP.fwd_parent_notOutput hFwdT, decide_eq_true_eq.mpr hvOut] at hOutT; cases hOutT

private theorem SimCtx.funcOut_notConst (ctx : SimCtx) {f : Func} (hfMem : f ∈ ctx.spec.funcs)
    {o : FuncOutput} (ho : o ∈ f.outputs) {bo : BufferExpr} (hboM : bo ∈ ctx.spec.buffers ∧ bo.sym = o.buffer) : bo.constant.isNone = true := by
  cases hcb : bo.constant with
  | none => rfl | some _ => exact absurd hboM.2.symm ((ctx.ha.resolved_valid.buffers_disjoint_args_lets bo hboM.1).2.2 (by simp [hcb]) f hfMem o ho)

private theorem SimCtx.funcOut_internal_of_not_extOut (ctx : SimCtx) {f : Func} (hfMem : f ∈ ctx.spec.funcs)
    {o : FuncOutput} (ho : o ∈ f.outputs) (hNotOut : o.buffer ∉ ctx.spec.outputs) :
    ∃ bo : BufferExpr, ctx.spec.findBuffer? o.buffer = some bo ∧ bo.sym = o.buffer ∧ IsInternalBuf ctx.spec bo ∧ ctx.spec.findProducer? bo.sym = some f := by
  have hv := ctx.ha.resolved_valid; obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f hfMem o ho
  have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
  have hni : bo.sym ∉ ctx.spec.inputs := fun hIn => let ⟨_, _, _, hNoOut⟩ := hv.inputs_valid bo.sym hIn; hNoOut f hfMem o ho hboM.2.symm
  have hProd := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, hboM.2.symm⟩
  exact ⟨bo, hfbo, hboM.2, ⟨hboM.1, hni, hboM.2 ▸ hNotOut, ctx.funcOut_notConst hfMem ho hboM, by simp [hProd]⟩, hProd⟩

private theorem SimCtx.funcOut_root_mutable (ctx : SimCtx) {f : Func} (hfMem : f ∈ ctx.spec.funcs)
    {o : FuncOutput} (ho : o ∈ f.outputs) (hNotElim : ctx.al.isEliminatedProducer o.buffer = false) : IsMutableRoot ctx o.buffer := by
  by_cases hOut : o.buffer ∈ ctx.spec.outputs
  · exact ctx.isMutableRoot_of_extOut hOut
  · obtain ⟨bo, _, hboSym, hInt, _⟩ := ctx.funcOut_internal_of_not_extOut hfMem ho hOut
    exact hboSym ▸ ctx.root_mutable_of_not_elim hInt (hboSym ▸ hNotElim)

/-- Every declared buffer in `spec` that is an external input, external output, constant,
    or produced internal buffer has an entry in `ctx.valMap`. -/
theorem SimCtx.valMap_some_of_used (ctx : SimCtx) {v : Var}
    (hUsed : v ∈ ctx.spec.inputs ∨ v ∈ ctx.spec.outputs ∨
      (∃ b ∈ ctx.spec.buffers, b.sym = v ∧ b.constant.isSome = true) ∨
      (ctx.spec.findProducer? v).isSome = true) :
    ∃ mb, ctx.valMap v = some mb := by
  have hv := ctx.ha.resolved_valid
  have hProdVal : ∀ {g : Func} {o : FuncOutput}, g ∈ ctx.spec.funcs → o ∈ g.outputs → ∃ mb, ctx.valMap o.buffer = some mb := by
    intro g o hg ho; obtain ⟨_, _, _, hKS⟩ := ctx.hValMap.2.2 g hg; cases hk : g.kind <;> rw [hk] at hKS
    · obtain ⟨_, _, _, _, hOD⟩ := hKS; obtain ⟨k, hkO, hgkO⟩ := List.getElem_of_mem ho
      obtain ⟨mb, hmb, _⟩ := hOD k o (by rw [List.getElem?_eq_getElem hkO, hgkO]); exact ⟨mb, hmb⟩
    · obtain ⟨mb, hmb, _⟩ := hKS o ho; exact ⟨mb, hmb⟩
  rcases hUsed with hIn | hOut | ⟨b, hbM, hbS, hC⟩ | hProd
  · obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hIn
    exact ⟨_, ctx.hValMap.1 i v (ctx.inBufs[i]'(ctx.inBufs_len ▸ hi)) (by rw [List.getElem?_eq_getElem hi, hgi]) (List.getElem?_eq_getElem (ctx.inBufs_len ▸ hi))⟩
  · obtain ⟨_, _, _, g, hg, o, ho, hob⟩ := hv.outputs_valid v hOut; exact hob ▸ hProdVal hg ho
  · obtain ⟨cb, hcb⟩ := Option.isSome_iff_exists.mp hC; exact ⟨_, hbS ▸ ctx.hValMap.2.1 b cb hbM hcb⟩
  · obtain ⟨g, hfg⟩ := Option.isSome_iff_exists.mp hProd
    obtain ⟨hg, o, ho, hob⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hfg; exact hob ▸ hProdVal hg ho

section SimInvHelpers
variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}

private theorem SimInv.extOut_alloc (hInv : SimInv ctx r env live done st) {ob0 : BufferVal} (hMem : ob0 ∈ ctx.outBufs) {c : Coord} (hc : ob0.ContainsCoord c) :
    ∃ id0 a0 aSt, ob0.backing = .alloc id0 ∧ ctx.st₀.heap.get? id0 = some a0 ∧ st.heap.get? id0 = some aSt ∧ aSt.dims = a0.dims := by
  obtain ⟨id0, hId0⟩ := ctx.outBuf_hasAlloc ob0 hMem (nonEmpty_of_contains (ctx.outBuf_nonBroadcast ob0 hMem) hc)
  have hL0 := ctx.outBuf_isLive₀ ob0 hMem id0 hId0
  cases hg0 : ctx.st₀.heap.get? id0 with
  | none => simp [Heap.isLive, hg0] at hL0
  | some a0 => obtain ⟨aSt, hgSt, hD1, _⟩ := hInv.hFrame.2 ob0 id0 a0 hMem hId0 hg0; exact ⟨id0, a0, aSt, hId0, hg0, hgSt, hD1⟩

private theorem SimInv.mutAlloc (hInv : SimInv ctx r env live done st) {b : BufferExpr} {info : LiveBufInfo}
    (hfb : ctx.spec.findBuffer? b.sym = some b) (hLv : live b.sym = some info) (hNI : info.rootSym ∉ ctx.spec.inputs)
    (hNC : ∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true) {c : Coord} (hcFull : info.fullBuf.ContainsCoord c) :
    ∃ id aSt, info.rootBacking = .alloc id ∧ st.heap.get? id = some aSt ∧ aSt.dims = info.allocDims := by
  have hLP := hInv.hLiveProps b info hfb hLv; obtain ⟨_, hcRoot, _⟩ := hLP.hFullToRoot c hcFull
  cases hLP.hRoot with
  | internal _ _ id hIR => obtain ⟨aSt, hgSt, _, hDSt, _⟩ := hIR.alloc_alive; exact ⟨id, aSt, hIR.rootBacking_eq, hgSt, hDSt⟩
  | extOut _ ob0 hOR =>
    obtain ⟨id0, a0, aSt, hId0, hg0, hgSt, hD1⟩ := hInv.extOut_alloc (List.mem_of_getElem? hOR.outBuf_at) (hOR.rootBuf_eq ▸ hcRoot)
    exact ⟨id0, aSt, hOR.rootBacking_eq.trans hId0, hgSt, hD1.trans (hOR.allocDims_eq id0 a0 hId0 hg0).symm⟩
  | extIn _ _ hInR => exact absurd (List.mem_of_getElem? hInR.input_at) hNI
  | constBuf rb _ hCR => have := hNC rb hCR.findBuffer; simp [hCR.constant_eq] at this

private theorem SimInv.classify_outBuf (hInv : SimInv ctx r env live done st) (hLiveComp : LiveCompAt ctx r live)
    {f : Func} (hfMem : f ∈ ctx.spec.funcs) (hComp : ctx.ap.resolved.computeAt f.id = r) {outBufs : List BufferVal}
    (hLkOut : lookupBuffers env (f.outputs.map (·.buffer)) = .ok outBufs) (hLenOut : outBufs.length = f.outputs.length)
    {k : Nat} {ob : BufferVal} (hob : outBufs[k]? = some ob) : ∃ o : FuncOutput, f.outputs[k]? = some o ∧ OutCls ctx r env live done st f o ob := by
  have hv := ctx.ha.resolved_valid; have hkO : k < f.outputs.length := hLenOut ▸ (List.getElem?_eq_some_iff.mp hob).1
  set o := f.outputs[k]; have ho : o ∈ f.outputs := List.getElem_mem hkO
  have hLkK := (lookupBuffers_ok_iff.mp hLkOut).2 k o.buffer ob (by rw [List.getElem?_map, List.getElem?_eq_getElem hkO]; rfl) hob
  refine ⟨o, List.getElem?_eq_getElem hkO, ?_⟩
  by_cases hOut : o.buffer ∈ ctx.spec.outputs
  · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hOut; have hjB : j < ctx.outBufs.length := ctx.outBufs_len ▸ hj
    exact Or.inl ⟨j, ctx.outBufs[j], by rw [List.getElem?_eq_getElem hj, hgj], List.getElem?_eq_getElem hjB,
      hInv.extOutValid (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB) hLkK⟩
  · obtain ⟨bo, hfbo, hboSym, hInt, hProd⟩ := ctx.funcOut_internal_of_not_extOut hfMem ho hOut
    obtain ⟨info, hLv⟩ := Option.isSome_iff_exists.mp (hLiveComp bo hInt (LoopNest.Ancestor.trans
      (hv.storeAt_internal_valid bo hInt.mem hInt.notInput hInt.notOutput hInt.notConst f hProd).2.1 (hComp ▸ (hv.func_scopes_valid f hfMem).2.2)))
    have hLkI : env.lookupBuf o.buffer = some info.curBuf := hboSym ▸ (hInv.hLiveProps bo info (hboSym ▸ hfbo) hLv).hEnvCur
    rw [hLkI, Option.some.injEq] at hLkK; subst ob; exact Or.inr ⟨bo, info, hfbo, hboSym, hInt, hProd, hLv, rfl⟩

private theorem SimInv.outBuf_rootBacking_of_alloc (hInv : SimInv ctx r env live done st) (hLiveComp : LiveCompAt ctx r live)
    {f : Func} (hfMem : f ∈ ctx.spec.funcs) (hComp : ctx.ap.resolved.computeAt f.id = r) {outBufs : List BufferVal}
    (hLkOut : lookupBuffers env (f.outputs.map (·.buffer)) = .ok outBufs) (hLenOut : outBufs.length = f.outputs.length)
    {k : Nat} {ob : BufferVal} {id : AllocId} (hob : outBufs[k]? = some ob) (hbk : ob.backing = .alloc id) :
    ∃ fo bk, f.outputs[k]? = some fo ∧ bk = .alloc id ∧
      ((∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some fo.buffer ∧ ctx.outBufs[j]? = some ob0 ∧ bk = ob0.backing) ∨
       (∃ b info, ctx.spec.findBuffer? fo.buffer = some b ∧ live b.sym = some info ∧ bk = info.rootBacking)) := by
  obtain ⟨fo, hfo, hCls⟩ := hInv.classify_outBuf hLiveComp hfMem hComp hLkOut hLenOut hob
  rcases hCls with ⟨j, ob0, hj, hob0, hEO⟩ | ⟨b, info, hfb, hbSym, _, _, hLv, rfl⟩
  · exact ⟨fo, ob0.backing, hfo, by rcases hEO.backing_ok with h | h <;> grind, Or.inl ⟨j, ob0, hj, hob0, rfl⟩⟩
  · exact ⟨fo, info.rootBacking, hfo, by rcases (hInv.hLiveProps b info (hbSym ▸ hfb) hLv).hCurBacking with h | h <;> grind, Or.inr ⟨b, info, hfb, hLv, rfl⟩⟩

end SimInvHelpers

/-- Helper: `evalPureBox` of all outputs of a non-eliminated `sf` at `r` from `SimInv`. -/
theorem SimInv.evalOutBoxes_at_r {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hNotElim : ∀ o ∈ sf.orig.outputs, ctx.al.isEliminatedProducer o.buffer = false) :
    ∃ (outBoxesR : List BoxExpr) (eOutBoxesR : List (List (Option Int × Option Int))) (outBufsC : List BufferVal),
      sf.orig.outputs.mapM (fun o => ctx.fp.curBoundsAt r o.buffer) = some outBoxesR ∧
      outBoxesR.length = sf.orig.outputs.length ∧
      eOutBoxesR.length = outBoxesR.length ∧
      lookupBuffers env (sf.orig.outputs.map (·.buffer)) = .ok outBufsC ∧
      outBufsC.length = sf.orig.outputs.length ∧
      (∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
        outBoxesR[k]? = some ob → eOutBoxesR[k]? = some eob →
        evalPureBox ctx.opEnv.exprFns env ob = .ok eob) ∧
      (∀ (k : Nat) (o : FuncOutput) (curB : BufferVal) (eob : List (Option Int × Option Int)),
        sf.orig.outputs[k]? = some o → outBufsC[k]? = some curB → eOutBoxesR[k]? = some eob →
        ∀ c : Coord, curB.ContainsCoord c ↔ MathBuf.CoordInOptBox eob c) := by
  have hv := ctx.ha.resolved_valid; have hfMem := (ctx.ha.sanFuncs_props sf hsf).orig_mem
  have hPerOut (k : Nat) (hk : k < sf.orig.outputs.length) :
      ∃ t : BoxExpr × OptBox × BufferVal, ctx.fp.curBoundsAt r (sf.orig.outputs[k]'hk).buffer = some t.1 ∧
        evalPureBox ctx.opEnv.exprFns env t.1 = .ok t.2.1 ∧ env.lookupBuf (sf.orig.outputs[k]'hk).buffer = some t.2.2 ∧
        (∀ c : Coord, t.2.2.ContainsCoord c ↔ MathBuf.CoordInOptBox t.2.1 c) := by
    set o := sf.orig.outputs[k]; have ho : o ∈ sf.orig.outputs := List.getElem_mem hk
    have hAncF : ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt sf.orig.id) := by rw [hComp]; exact LoopNest.Ancestor.refl r
    by_cases hOut : o.buffer ∈ ctx.spec.outputs
    · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hOut; have hjB : j < ctx.outBufs.length := ctx.outBufs_len ▸ hj
      obtain ⟨curOb, hEO⟩ := hInv.hExtOut j o.buffer ctx.outBufs[j] (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)
      obtain ⟨curBox, eCurBox, hBox, hEv, hIff⟩ := hEO.curDom ⟨sf.orig, (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, rfl⟩, hAncF⟩
      exact ⟨(curBox, eCurBox, curOb), hBox, hEv, hEO.env_lookup, hIff⟩
    · obtain ⟨bo, hfbo, hboSym, hInt, hProd⟩ := ctx.funcOut_internal_of_not_extOut hfMem ho hOut
      obtain ⟨info, hLv⟩ := Option.isSome_iff_exists.mp (hLiveComp bo hInt (LoopNest.Ancestor.trans
        (hv.storeAt_internal_valid bo hInt.mem hInt.notInput hInt.notOutput hInt.notConst sf.orig hProd).2.1 (hComp ▸ (hv.func_scopes_valid sf.orig hfMem).2.2)))
      have hLP := hInv.hLiveProps bo info (hboSym ▸ hfbo) hLv
      obtain ⟨hNI, hNC⟩ := ctx.root_mutable_of_not_elim hInt (hboSym ▸ hNotElim o ho)
      obtain ⟨curBox, eCurBox, hBox, hEv, hIff, _⟩ := hLP.hCurDom ⟨sf.orig, hProd, hAncF⟩ (hLP.hRootSym ▸ hNI) (hLP.hRootSym ▸ hNC)
      exact ⟨(curBox, eCurBox, info.curBuf), hboSym ▸ hBox, hEv, hboSym ▸ hLP.hEnvCur, hIff⟩
  let f (k : Fin sf.orig.outputs.length) := Classical.choose (hPerOut k.1 k.2)
  have hf (k : Nat) (hk : k < sf.orig.outputs.length) := Classical.choose_spec (hPerOut k hk)
  refine ⟨List.ofFn (fun k => (f k).1), List.ofFn (fun k => (f k).2.1), List.ofFn (fun k => (f k).2.2), ?_, by simp, by simp, ?_, by simp, ?_, ?_⟩
  · rw [list_mapM_option_eq_some_iff]; refine ⟨by simp, fun k o ob ho hob => ?_⟩
    obtain ⟨hk, rfl⟩ := ofFn_getElem?_eq_some hob; rw [List.getElem?_eq_getElem hk, Option.some.injEq] at ho; subst o; exact (hf k hk).1
  · rw [lookupBuffers_ok_iff]; refine ⟨by simp, fun k v bv hv' hbv => ?_⟩
    obtain ⟨hk, rfl⟩ := ofFn_getElem?_eq_some hbv; rw [List.getElem?_map, List.getElem?_eq_getElem hk] at hv'; cases hv'; exact (hf k hk).2.2.1
  · intro k ob eob hob heob; obtain ⟨hk, rfl⟩ := ofFn_getElem?_eq_some hob; obtain ⟨_, rfl⟩ := ofFn_getElem?_eq_some heob; exact (hf k hk).2.1
  · intro k _ curB eob _ hcur heob; obtain ⟨hk, rfl⟩ := ofFn_getElem?_eq_some hcur; obtain ⟨_, rfl⟩ := ofFn_getElem?_eq_some heob; exact (hf k hk).2.2.2

section CallInputHelpers
variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}

private theorem SimInv.lookupCallInput_one (hInv : SimInv ctx r env live done st) (hLiveComp : LiveCompAt ctx r live)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs) (hComp : ctx.ap.resolved.computeAt sf.orig.id = r) {i : Nat} (hi : i < sf.inputs.length) :
    ∃ ib : BufferVal, env.lookupBuf (inputSymForUse ctx.ap (sf.inputs[i]'hi).orig.buffer) = some ib ∧
      (∀ id, ib.backing = .alloc id → st.heap.isLive id = true) ∧ InCls ctx live (sf.inputs[i]'hi).orig.buffer ib := by
  have hv := ctx.ha.resolved_valid; have hSfP := ctx.ha.sanFuncs_props sf hsf; have hiO : i < sf.orig.inputs.length := hSfP.inputs_len ▸ hi
  set sinp := sf.inputs[i]
  have hOrigMem : sinp.orig ∈ sf.orig.inputs :=
    (hSfP.inputProps i sinp sf.orig.inputs[i] (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hiO)).orig_eq ▸ List.getElem_mem hiO
  obtain ⟨b, hfb, _, _, _, _, hSrcCase⟩ := hv.funcs_inputs_valid sf.orig hSfP.orig_mem sinp.orig hOrigMem
  have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  by_cases hIn : sinp.orig.buffer ∈ ctx.spec.inputs
  · obtain ⟨k, hkI, hgkI⟩ := List.getElem_of_mem hIn; have hkB : k < ctx.inBufs.length := ctx.inBufs_len ▸ hkI
    have hSymEq : inputSymForUse ctx.ap sinp.orig.buffer = sinp.orig.buffer := hbMem.2 ▸ inputSymForUse_eq_self_of_extOrConst ctx.ha hbMem.1 (Or.inl (hbMem.2 ▸ hIn))
    exact ⟨ctx.inBufs[k], by rw [hSymEq]; exact hInv.hExtIn k _ _ (by rw [List.getElem?_eq_getElem hkI, hgkI]) (List.getElem?_eq_getElem hkB),
      fun _ hbk => ctx.inBuf_isLive hInv.hFrame (List.getElem_mem hkB) hbk, Or.inl ⟨k, by rw [List.getElem?_eq_getElem hkI, hgkI], List.getElem?_eq_getElem hkB⟩⟩
  · cases hcb : b.constant with
    | some cb =>
      have hSymEq : inputSymForUse ctx.ap sinp.orig.buffer = sinp.orig.buffer :=
        hbMem.2 ▸ inputSymForUse_eq_self_of_extOrConst ctx.ha hbMem.1 (Or.inr (Or.inr (by simp [hcb])))
      exact ⟨BufferVal.ofConst cb, by rw [hSymEq, ← hbMem.2]; exact hInv.hConst b hbMem.1 cb hcb,
        fun _ hbk => by simp [BufferVal.ofConst] at hbk, Or.inr (Or.inl ⟨b, cb, hfb, hcb, rfl⟩)⟩
    | none =>
      have hno : b.sym ∉ ctx.spec.outputs := hbMem.2 ▸ hv.outputs_sinks sf.orig hSfP.orig_mem sinp.orig hOrigMem
      obtain ⟨prod, hProdMem, oP, hoP, hProdBuf⟩ := (hSrcCase.resolve_left hIn).resolve_left (by simp [hcb])
      have hProd := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hProdMem, oP, hoP, hProdBuf.trans hbMem.2.symm⟩
      have hInt : IsInternalBuf ctx.spec b := ⟨hbMem.1, hbMem.2 ▸ hIn, hno, by simp [hcb], by simp [hProd]⟩
      obtain ⟨info, hLv⟩ := Option.isSome_iff_exists.mp (hLiveComp b hInt
        (hComp ▸ (hv.storeAt_internal_valid b hbMem.1 (hbMem.2 ▸ hIn) hno (by simp [hcb]) prod hProd).2.2 sf.orig hSfP.orig_mem ⟨sinp.orig, hOrigMem, hbMem.2.symm⟩))
      have hLP := hInv.hLiveProps b info (hbMem.2 ▸ hfb) hLv
      exact ⟨info.fullBuf, hbMem.2 ▸ hLP.hEnvFull,
        fun id hbk => hInv.live_alloc_isLive (hbMem.2 ▸ hfb) hLv (by rcases hLP.hFullBacking with h | h <;> grind), Or.inr (Or.inr ⟨b, info, hfb, hInt, hLv, rfl⟩)⟩

private theorem SimInv.lookupCallInput_agree_internal (hInv : SimInv ctx r env live done st)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs) {opId : OpId} {origScalars : List Expr} {attrs : CallAttrs}
    (hk : sf.orig.kind = .call opId origScalars attrs) (hComp : ctx.ap.resolved.computeAt sf.orig.id = r) (hPre : PreFuncInputsDone ctx r env done sf.orig)
    {outBoxesR : List BoxExpr} {eOutBoxesR : List OptBox} (hOBR : sf.orig.outputs.mapM (fun o => ctx.fp.curBoundsAt r o.buffer) = some outBoxesR)
    (hLenER : eOutBoxesR.length = outBoxesR.length) (hEvR : EvBoxes ctx env outBoxesR eOutBoxesR)
    {j i : Nat} {o : FuncOutput} {eobR reqBox : OptBox} {c cSrc : Coord}
    {sinp : SanitizedFuncInput} {inp : FuncInput} {b : BufferExpr} {info : LiveBufInfo} {b₂ : MathBuf}
    (ho : sf.orig.outputs[j]? = some o) (heobR : eOutBoxesR[j]? = some eobR) (hc : MathBuf.CoordInOptBox eobR c)
    (hsinpAt : sf.inputs[i]? = some sinp) (hinp : sf.orig.inputs[i]? = some inp) (hfb : ctx.spec.findBuffer? sinp.orig.buffer = some b)
    (hInt : IsInternalBuf ctx.spec b) (hLv : live b.sym = some info) (hVM : ctx.valMap inp.buffer = some b₂)
    (hReqOrig : evalPureBox ctx.opEnv.exprFns (bindOutputCoords ctx.rootEnv o.dims c) inp.bounds = .ok reqBox) (hcSrc : MathBuf.CoordInOptBox reqBox cSrc) :
    st.heap.readBuf info.fullBuf cSrc = b₂.data cSrc := by
  have hv := ctx.ha.resolved_valid; have hSfP := ctx.ha.sanFuncs_props sf hsf; have hSinpP := hSfP.inputProps i sinp inp hsinpAt hinp
  have hOrigI := hSinpP.orig_eq; have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb; have hLP := hInv.hLiveProps b info (hbMem.2 ▸ hfb) hLv
  obtain ⟨prod, hProd⟩ := Option.isSome_iff_exists.mp hInt.hasProducer
  obtain ⟨hInCropPlain, _, hOutSlicePlain⟩ := hv.call_inputs_plain sf.orig hSfP.orig_mem opId origScalars attrs hk inp (List.mem_of_getElem? hinp)
  have hSinpSlicePlain : sinp.outputSlice.all Option.isNone = true := by
    rw [List.all_eq_true]; intro s? hs?; obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hs?
    have hSh := hSinpP.outputSlice_isSome d; rw [List.getElem?_eq_getElem hd, hgd] at hSh
    cases hOD : inp.outputSlice[d]? with
    | none => cases s? <;> simp_all
    | some os? => have := List.all_eq_true.mp hOutSlicePlain os? (List.mem_of_getElem? hOD); cases os? <;> cases s? <;> simp_all
  have hEvU : evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok (List.replicate sinp.inputCrop.length (none, none)) := by
    rw [evalPureBox_eq_ok_iff]; refine ⟨by simp, fun d iv eiv hiv heiv => ?_⟩
    have hdO : d < inp.inputCrop.length := hSinpP.inputCrop_len ▸ (List.getElem?_eq_some_iff.mp hiv).1
    obtain ⟨h1, h2, _⟩ := hSinpP.eval_inputCrop_dim ctx.hSan d iv inp.inputCrop[d] hiv (List.getElem?_eq_getElem hdO)
    have hU := List.all_eq_true.mp hInCropPlain _ (List.getElem_mem hdO); simp only [isUnconstrainedInterval, Bool.and_eq_true, Option.isNone_iff_eq_none] at hU
    simp only [List.getElem?_replicate] at heiv; split at heiv <;> simp_all [evalPureInterval]
    cases hm : iv.min <;> cases hM : iv.max <;> simp_all [bind, Except.bind]
  have hInAnc := input_in_scopeBounds_of_anc ctx.hf hsf hInv.hr (by rw [hComp]; exact LoopNest.Ancestor.refl r)
    hInv.foldIntEnv hInv.hAncLV hOBR hLenER hEvR ho heobR hc (List.mem_of_getElem? hsinpAt) hfb hInt.notInput hInt.notConst hProd
    (by rw [dropSlicedCoords_of_all_none hSinpSlicePlain c,
      evalPureBox_sanBounds_eq ctx.ha ctx.hSan hInv.hAg0 hsf (List.mem_of_getElem? hsinpAt) (List.mem_of_getElem? ho) c, hOrigI]; exact hReqOrig)
    hEvU hcSrc (fun d lo? hi? hd => by simp only [List.getElem?_replicate] at hd; split at hd <;> simp_all; rcases hd with ⟨rfl, rfl⟩; simp)
  by_cases hExtRo : info.rootSym ∈ ctx.spec.inputs ∨ ∃ rb, ctx.spec.findBuffer? info.rootSym = some rb ∧ rb.constant.isSome = true
  · obtain ⟨rb, hfrb, hKind⟩ : ∃ rb, ctx.spec.findBuffer? info.rootSym = some rb ∧ (rb.sym ∈ ctx.spec.inputs ∨ rb.constant.isSome = true) := by
      rcases hExtRo with hInR | ⟨rb, hfrb, hCR⟩
      · obtain ⟨rb, hfrb, _⟩ := hv.inputs_valid info.rootSym hInR; exact ⟨rb, hfrb, Or.inl (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb).2.symm ▸ hInR)⟩
      · exact ⟨rb, hfrb, Or.inr hCR⟩
    have hrbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb
    have hNotFwdPad : ∀ p tr, ctx.al.forest.parentOf? b.sym = some (p, tr) → ¬ (tr.isForward = true ∧ tr.isPadded = true) := by
      intro p tr hPar ⟨_, hPadT⟩; have hMemP := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hPar
      obtain ⟨rn, hfn, hRnV⟩ := ctx.ha.nodes_complete rb hrbM.1
      have hPadF := ((ctx.hal.edges_valid b.sym p tr hMemP).extRootProps rn ((hLP.hRootSym.trans (ctx.hal.acyclic b.sym p tr hMemP).2) ▸ hrbM.2 ▸ hfn)
        (hKind.imp (fun h => hRnV.isInput_eq.trans (decide_eq_true_eq.mpr h)) (fun h => hRnV.isConstant_eq.trans h))).unpadded
      rw [hPadT] at hPadF; cases hPadF
    obtain ⟨mbRoot, hmbRoot⟩ := ctx.valMap_some_of_used (hKind.elim (fun h => Or.inl (hrbM.2 ▸ h)) (fun h => Or.inr (Or.inr (Or.inl ⟨rb, hrbM.1, hrbM.2, h⟩))))
    rcases hLP.readExtRo hInt (by rw [hbMem.2, hOrigI]; exact hVM) hmbRoot hNotFwdPad hExtRo with hAll | ⟨box0, eBox0, hBox0, hEvBox0, hOnBox0⟩
    · exact hAll cSrc
    · obtain ⟨box0', hBox0', _, hSafe0, _⟩ := ctx.ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) b hInt.mem
      rw [hBox0, Option.some.injEq] at hBox0'; subst box0'
      exact hOnBox0 cSrc (hInAnc 0 (LoopNest.root_ancestor hv.tree_wf hInv.hr)
        (LoopNest.root_ancestor hv.tree_wf (hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.1)
        box0 eBox0 hBox0 ((evalPureBox_agreeOn_scope hSafe0 hInv.hAg0).trans hEvBox0))
  · push Not at hExtRo
    have hNotConstR : ∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true :=
      fun rb hfrb => by cases hcb : rb.constant with | none => rfl | some _ => exact absurd (by simp [hcb]) (hExtRo.2 rb hfrb)
    obtain ⟨allocBox, eAllocBox, hAllocBox, hEvAlloc, hFullIff, _⟩ := (hLP.hMutable hExtRo.1 hNotConstR).allocBox_ok
    obtain ⟨_, _, _, hStAncR⟩ := hInv.hLiveSound b.sym info hLv
    obtain ⟨r_anc, inBoxAnc, eInAnc, hAncR, hAncP, hInBoxAnc, hEvInAnc, hDoneAnc⟩ :=
      hPre inp (List.mem_of_getElem? hinp) b prod (hOrigI ▸ hfb) hInt hProd ⟨hLP.hRootSym ▸ hExtRo.1, hLP.hRootSym ▸ hNotConstR⟩
    exact ((hLP.hValDone b₂ (by rw [hbMem.2, hOrigI]; exact hVM)).done_cell cSrc
      ((hFullIff cSrc).mpr (hInAnc _ hStAncR (LoopNest.Ancestor.trans
        (hv.storeAt_internal_valid b hInt.mem hInt.notInput hInt.notOutput hInt.notConst prod hProd).2.1
        (hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.2) allocBox eAllocBox hAllocBox hEvAlloc))
      (hDoneAnc cSrc (hInAnc r_anc hAncR hAncP inBoxAnc eInAnc hInBoxAnc hEvInAnc))).1

end CallInputHelpers

/-- Helper: lookup all runtime input buffers of `sf` via `inputSymForUse`, plus agreement with `inMBs`
    under `RespectsBounds` for `.call` funcs. -/
theorem SimInv.lookupCallInputs {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {opId : OpId} {origScalars : List Expr} {attrs : CallAttrs}
    (hk : sf.orig.kind = .call opId origScalars attrs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig) :
    ∃ inBufsC : List BufferVal,
      lookupBuffers env (sf.inputs.map fun sinp => inputSymForUse ctx.ap sinp.orig.buffer) = .ok inBufsC ∧
      inBufsC.length = sf.orig.inputs.length ∧
      (∀ b ∈ inBufsC, ∀ id, b.backing = .alloc id → st.heap.isLive id = true) ∧
      (∀ (i : Nat) (ib : BufferVal) (sinp : SanitizedFuncInput),
        inBufsC[i]? = some ib → sf.inputs[i]? = some sinp →
        (∃ k : Nat, ctx.spec.inputs[k]? = some sinp.orig.buffer ∧ ctx.inBufs[k]? = some ib) ∨
        (∃ b cb, ctx.spec.findBuffer? sinp.orig.buffer = some b ∧ b.constant = some cb ∧ ib = BufferVal.ofConst cb) ∨
        (∃ b info, ctx.spec.findBuffer? sinp.orig.buffer = some b ∧ IsInternalBuf ctx.spec b ∧
          live b.sym = some info ∧ ib = info.fullBuf)) ∧
      (∀ {outBoxesR : List BoxExpr} {eOutBoxesR : List (List (Option Int × Option Int))},
        sf.orig.outputs.mapM (fun o => ctx.fp.curBoundsAt r o.buffer) = some outBoxesR →
        eOutBoxesR.length = outBoxesR.length →
        (∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
          outBoxesR[k]? = some ob → eOutBoxesR[k]? = some eob → evalPureBox ctx.opEnv.exprFns env ob = .ok eob) →
        ∀ (inMBs : List MathBuf),
          inMBs.length = sf.orig.inputs.length →
          (∀ (i : Nat) (inp : FuncInput), sf.orig.inputs[i]? = some inp →
            ∃ b, ctx.valMap inp.buffer = some b ∧ inMBs[i]? = some b) →
          ∀ (j : Nat) (o : FuncOutput) (eobR : List (Option Int × Option Int)),
            sf.orig.outputs[j]? = some o → eOutBoxesR[j]? = some eobR →
            ∀ c : Coord, MathBuf.CoordInOptBox eobR c →
              ∀ (i : Nat) (inp : FuncInput) (b₁ b₂ : MathBuf) (reqBox : List (Option Int × Option Int)),
                sf.orig.inputs[i]? = some inp →
                (inBufsC.map (readMathBuf st.heap))[i]? = some b₁ →
                inMBs[i]? = some b₂ →
                evalPureBox ctx.opEnv.exprFns (bindOutputCoords ctx.rootEnv o.dims c) inp.bounds = .ok reqBox →
                MathBuf.AgreeOnOptBox reqBox b₁ b₂) := by
  have hv := ctx.ha.resolved_valid; have hSfP := ctx.ha.sanFuncs_props sf hsf
  have hPerIn (i : Nat) (hi : i < sf.inputs.length) := hInv.lookupCallInput_one hLiveComp hsf hComp hi
  let inBufsC : List BufferVal := List.ofFn fun i : Fin sf.inputs.length => Classical.choose (hPerIn i.1 i.2)
  have hCases (i : Nat) (ib : BufferVal) (sinp : SanitizedFuncInput) (hib : inBufsC[i]? = some ib) (hsinp : sf.inputs[i]? = some sinp) :
      InCls ctx live sinp.orig.buffer ib := by
    obtain ⟨hi, rfl⟩ := ofFn_getElem?_eq_some hib; rw [List.getElem?_eq_getElem hi, Option.some.injEq] at hsinp; subst sinp
    exact (Classical.choose_spec (hPerIn i hi)).2.2
  refine ⟨inBufsC, ?_, by simp [inBufsC, hSfP.inputs_len], ?_, hCases, ?_⟩
  · rw [lookupBuffers_ok_iff]; refine ⟨by simp [inBufsC], fun i v bv hv' hbv => ?_⟩
    obtain ⟨hi, rfl⟩ := ofFn_getElem?_eq_some hbv; rw [List.getElem?_map, List.getElem?_eq_getElem hi] at hv'; cases hv'
    exact (Classical.choose_spec (hPerIn i hi)).1
  · intro b hb id hbk; obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hb; have hiS : i < sf.inputs.length := by simpa [inBufsC] using hi
    exact (Classical.choose_spec (hPerIn i hiS)).2.1 id ((by rw [← hgi]; simp [inBufsC] : b = Classical.choose (hPerIn i hiS)) ▸ hbk)
  · intro outBoxesR eOutBoxesR hOBR hLenER hEvR inMBs _ hInMBs j o eobR ho heobR c hc i inp b₁ b₂ reqBox hinp hb₁ hb₂ hReqOrig cSrc hcSrc
    have hiS : i < sf.inputs.length := hSfP.inputs_len.symm ▸ (List.getElem?_eq_some_iff.mp hinp).1
    have hsinpAt : sf.inputs[i]? = some sf.inputs[i] := List.getElem?_eq_getElem hiS
    have hOrigI := (hSfP.inputProps i sf.inputs[i] inp hsinpAt hinp).orig_eq; have hiIB : i < inBufsC.length := by simp [inBufsC, hiS]
    have : b₁ = readMathBuf st.heap inBufsC[i] := by rw [List.getElem?_map, List.getElem?_eq_getElem hiIB] at hb₁; simp_all
    subst b₁; obtain ⟨bVM, hVM, hMB2⟩ := hInMBs i inp hinp; rw [hb₂, Option.some.injEq] at hMB2; subst bVM
    rcases hCases i inBufsC[i] sf.inputs[i] (List.getElem?_eq_getElem hiIB) hsinpAt with
      ⟨k, hkV, hkB⟩ | ⟨b, cb, hfb, hcb, hibEq⟩ | ⟨b, info, hfb, hInt, hLv, hibEq⟩
    · have hVMIn := ctx.hValMap.1 k _ _ hkV hkB; rw [hOrigI, hVM, Option.some.injEq] at hVMIn; subst hVMIn
      rw [ctx.inBuf_read_eq hInv.hFrame (List.mem_of_getElem? hkB)]
    · rw [hibEq]; have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
      have hVMC := ctx.hValMap.2.1 b cb hbMem.1 hcb; rw [hbMem.2, hOrigI, hVM, Option.some.injEq] at hVMC; subst hVMC
      exact readBuf_ofConst_eq st.heap cb (call_const_in_bounds ctx.hf ctx.hSan ctx.hChecks hInv.hAg0 hsf hk
        hInv.hr hInv.foldIntEnv hInv.hAncLV hOBR hLenER hEvR ho heobR hc (List.mem_of_getElem? hsinpAt) hfb hcb
        (by rw [evalPureBox_sanBounds_eq ctx.ha ctx.hSan (fun _ _ => rfl) hsf (List.mem_of_getElem? hsinpAt) (List.mem_of_getElem? ho) c, hOrigI]
            exact hReqOrig) hcSrc)
    · rw [hibEq]; exact hInv.lookupCallInput_agree_internal hsf hk hComp hPre hOBR hLenER hEvR ho heobR hc hsinpAt hinp hfb hInt hLv hVM hReqOrig hcSrc

/-- Helper: evaluate hoisted scalar references `sf.scalarVars.map (fun (v, _) => Expr.var v)`
    to the exact original scalar values of a `.call` func. -/
theorem SimInv.evalCallScalars {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {opId : OpId} {origScalars : List Expr} {attrs : CallAttrs}
    (hk : sf.orig.kind = .call opId origScalars attrs) :
    ∃ scalars : List Int,
      evalIntExprList ctx.rtEnv.exprFns (fun _ => true) env st (sf.scalarVars.map fun (v, _) => Expr.var v) =
        .ok (scalars, st) ∧
      origScalars.mapM (evalPureInt ctx.opEnv.exprFns ctx.rootEnv) = .ok scalars := by
  have hCP := (ctx.ha.sanFuncs_props sf hsf).callProps opId origScalars attrs hk
  have hPure : isPureExprList (sf.scalarVars.map fun (v, _) => Expr.var v) = true := by
    induction sf.scalarVars with | nil => rfl | cons _ _ ih => simp [isPureExprList, isPureExpr, ih]
  have hPerSc (k : Nat) (hk' : k < sf.scalarVars.length) := hInv.hHoist sf.scalarVars[k] (hCP.scalarVars_mem _ (List.getElem_mem hk'))
  let scalars : List Int := List.ofFn fun k : Fin sf.scalarVars.length => Classical.choose (hPerSc k.1 k.2)
  have hSanSc : sf.scalars.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok scalars := by
    rw [list_mapM_except_ok_iff]; refine ⟨by simp [scalars, hCP.scalars_len, hCP.scalarVars_len], fun k e v he hv' => ?_⟩
    obtain ⟨hk', rfl⟩ := ofFn_getElem?_eq_some hv'; rw [← hCP.scalarVars_expr k sf.scalarVars[k] e (List.getElem?_eq_getElem hk') he]
    exact (Classical.choose_spec (hPerSc k hk')).1
  have hPureMap : (sf.scalarVars.map fun (v, _) => Expr.var v).mapM (evalPureInt ctx.rtEnv.exprFns env) = .ok scalars := by
    rw [list_mapM_map_except, list_mapM_except_ok_iff]; refine ⟨by simp [scalars], fun k p v hp hv' => ?_⟩
    obtain ⟨hk', rfl⟩ := ofFn_getElem?_eq_some hv'; rcases p with ⟨v0, e0⟩; rw [List.getElem?_eq_getElem hk', Option.some.injEq] at hp
    have hV : env v0 = some (.int (Classical.choose (hPerSc k hk'))) := by simpa [hp] using (Classical.choose_spec (hPerSc k hk')).2
    simp [evalPureInt, evalPureExpr, evalExpr, hV, Except.map, bind, Except.bind]
  exact ⟨scalars, (evalIntExprList_of_pure_ok_iff hPure).mpr ⟨hPureMap, rfl⟩, (hCP.eval_scalars ctx.hSan).symm.trans hSanSc⟩

/-! ### Decomposed Helpers for `SimInv.afterWrite` -/

private structure AfterWriteCtx where
  ctx : SimCtx
  r : LoopRef
  env : Env
  live : LiveMap
  done : DonePred
  st : RuntimeState
  h' : Heap
  sf : SanitizedFunc
  outBoxesR : List BoxExpr
  eOutBoxesR : List OptBox
  outBufs : List BufferVal
  hInv : SimInv ctx r env live done st
  hLiveComp : LiveCompAt ctx r live
  hsf : sf ∈ ctx.ap.sanFuncs
  hComp : ctx.ap.resolved.computeAt sf.orig.id = r
  hNotElim : ∀ o ∈ sf.orig.outputs, ctx.al.isEliminatedProducer o.buffer = false
  hOBR : sf.orig.outputs.mapM (fun o => ctx.fp.curBoundsAt r o.buffer) = some outBoxesR
  hLenOBR : outBoxesR.length = sf.orig.outputs.length
  hLenER : eOutBoxesR.length = outBoxesR.length
  hLkOut : lookupBuffers env (sf.orig.outputs.map (·.buffer)) = .ok outBufs
  hLenOut : outBufs.length = sf.orig.outputs.length
  hEvR : EvBoxes ctx env outBoxesR eOutBoxesR
  hOutDom : OutDom sf.orig outBufs eOutBoxesR
  hWF : HeapWrittenFrame outBufs st.heap h'
  hWritten : ∀ (k : Nat) (o : FuncOutput) (curB : BufferVal) (outMB : MathBuf),
    sf.orig.outputs[k]? = some o → outBufs[k]? = some curB → ctx.valMap o.buffer = some outMB →
    ∀ c : Coord, curB.ContainsCoord c → h'.readBuf curB c = outMB.data c

private def afterWriteDone (ctx : SimCtx) (live : LiveMap) (f : Func) (eOutBoxesR : List OptBox) (done : DonePred) : DonePred :=
  fun v c =>
    (done v c ∧ ∀ b info, ctx.spec.findBuffer? b.sym = some b → v = b.sym → live b.sym = some info →
      (∃ (k : Nat) (o : FuncOutput), f.outputs[k]? = some o ∧ ctx.al.forest.findRoot o.buffer = info.rootSym) →
      hasAnyFold ctx.fp info.rootSym = true →
      b.sym = info.rootSym ∧ ∀ cW, info.curBuf.ContainsCoord cW → foldCoord info.allocDims c ≠ foldCoord info.allocDims cW) ∨
    ∃ (k : Nat) (o : FuncOutput) (eobR : OptBox), f.outputs[k]? = some o ∧ eOutBoxesR[k]? = some eobR ∧ o.buffer = v ∧ MathBuf.CoordInOptBox eobR c

private theorem AfterWriteCtx.hfMem (aw : AfterWriteCtx) : aw.sf.orig ∈ aw.ctx.spec.funcs := (aw.ctx.ha.sanFuncs_props aw.sf aw.hsf).orig_mem
private theorem AfterWriteCtx.outRootMut (aw : AfterWriteCtx) {o : FuncOutput} (ho : o ∈ aw.sf.orig.outputs) : IsMutableRoot aw.ctx o.buffer :=
  aw.ctx.funcOut_root_mutable aw.hfMem ho (aw.hNotElim o ho)
private theorem AfterWriteCtx.classifyOut (aw : AfterWriteCtx) {k : Nat} {ob : BufferVal} (hob : aw.outBufs[k]? = some ob) :
    ∃ o : FuncOutput, aw.sf.orig.outputs[k]? = some o ∧ OutCls aw.ctx aw.r aw.env aw.live aw.done aw.st aw.sf.orig o ob :=
  aw.hInv.classify_outBuf aw.hLiveComp aw.hfMem aw.hComp aw.hLkOut aw.hLenOut hob
private theorem AfterWriteCtx.outBuf_at_of_env (aw : AfterWriteCtx) {k : Nat} {o : FuncOutput} {curB : BufferVal}
    (ho : aw.sf.orig.outputs[k]? = some o) (hEnv : aw.env.lookupBuf o.buffer = some curB) : aw.outBufs[k]? = some curB := by
  have hkB : k < aw.outBufs.length := aw.hLenOut.symm ▸ (List.getElem?_eq_some_iff.mp ho).1
  have hLkK := (lookupBuffers_ok_iff.mp aw.hLkOut).2 k o.buffer aw.outBufs[k] (by rw [List.getElem?_map, ho]; rfl) (List.getElem?_eq_getElem hkB)
  rw [hEnv, Option.some.injEq] at hLkK; rw [List.getElem?_eq_getElem hkB, ← hLkK]

private theorem AfterWriteCtx.out_eq_root_of_folded (aw : AfterWriteCtx) {o : FuncOutput} (ho : o ∈ aw.sf.orig.outputs)
    {rootSym : Var} (hSameR : aw.ctx.al.forest.findRoot o.buffer = rootSym) (hHasF : hasAnyFold aw.ctx.fp rootSym = true) : o.buffer = rootSym := by
  cases hP : aw.ctx.al.forest.parentOf? o.buffer with
  | none => rw [← hSameR, findRoot_of_parentOf?_none hP]
  | some _ =>
    exfalso; by_cases hOut : o.buffer ∈ aw.ctx.spec.outputs
    · rw [aw.ctx.extOut_unaliased hOut] at hP; cases hP
    · obtain ⟨bo, _, hboSym, hInt, _⟩ := aw.ctx.funcOut_internal_of_not_extOut aw.hfMem ho hOut
      have hUnf := aw.ctx.root_unfolded_of_aliased_not_elim hInt (hboSym ▸ hP) (hboSym ▸ aw.hNotElim o ho); rw [hboSym, hSameR, hHasF] at hUnf; cases hUnf

private theorem AfterWriteCtx.sameRoot_of_hit (aw : AfterWriteCtx) {b : BufferExpr} {info : LiveBufInfo} {id : AllocId}
    {kW : Nat} {obW : BufferVal} {oW : FuncOutput} (hfb : aw.ctx.spec.findBuffer? b.sym = some b) (hLv : aw.live b.sym = some info)
    (hRB : info.rootBacking = .alloc id) (hGetW : aw.outBufs[kW]? = some obW) (hbkW : obW.backing = .alloc id) (hoW : aw.sf.orig.outputs[kW]? = some oW) :
    aw.ctx.al.forest.findRoot oW.buffer = info.rootSym := by
  rw [(aw.hInv.hLiveProps b info hfb hLv).hRootSym]; by_contra hne
  obtain ⟨fo, bk, hfo, hbk', hK⟩ := aw.hInv.outBuf_rootBacking_of_alloc aw.hLiveComp aw.hfMem aw.hComp aw.hLkOut aw.hLenOut hGetW hbkW
  rw [hoW, Option.some.injEq] at hfo; subst fo
  exact aw.hInv.alloc_disj_of_root_ne hne (Or.inl (aw.outRootMut (List.mem_of_getElem? hoW)).1) (Or.inr hK) (Or.inr (Or.inr ⟨b, info, hfb, hLv, rfl⟩)) hbk' hRB

private theorem AfterWriteCtx.initAlloc_extOut (aw : AfterWriteCtx) {ob : BufferVal} {id : AllocId} {a0 : Alloc}
    (hob : ob ∈ aw.outBufs) (hbk : ob.backing = .alloc id) (hg0 : aw.ctx.st₀.heap.get? id = some a0) :
    ∃ (j : Nat) (ob0 : BufferVal), aw.ctx.outBufs[j]? = some ob0 ∧ ob0.backing = .alloc id ∧
      ∀ c, ob.ContainsCoord c → ∃ c0, ob0.ContainsCoord c0 ∧ ob.toAllocCoord c = ob0.toAllocCoord c0 := by
  obtain ⟨k, hkB, hgkB⟩ := List.getElem_of_mem hob; obtain ⟨o, ho, hCls⟩ := aw.classifyOut (by rw [List.getElem?_eq_getElem hkB, hgkB])
  rcases hCls with ⟨j, ob0, _, hob0, hEO⟩ | ⟨b, info, hfb, hbSym, _, _, hLv, rfl⟩
  · exact ⟨j, ob0, hob0, by rcases hEO.backing_ok with h | h <;> grind, fun c hc => let ⟨_, hc0, hM⟩ := hEO.toBase c hc; ⟨c, hc0, hM⟩⟩
  · have hLP := aw.hInv.hLiveProps b info (hbSym ▸ hfb) hLv
    have hRB : info.rootBacking = .alloc id := by rcases hLP.hCurBacking with h | h <;> grind
    cases hLP.hRoot with
    | internal _ _ id' hIR =>
      have hEq := hIR.rootBacking_eq; rw [hRB, BufBacking.alloc.injEq] at hEq; subst id'
      have := (List.getElem?_eq_some_iff.mp hg0).1; have := hIR.id_ge; omega
    | extOut j ob0 hOR =>
      exact ⟨j, ob0, hOR.outBuf_at, hOR.rootBacking_eq.symm.trans hRB, fun c hc => by
        obtain ⟨_, hcF, hCF⟩ := hLP.hCurToFull c hc; obtain ⟨_, hcR, hFR⟩ := hLP.hFullToRoot c hcF
        exact ⟨info.toRoot c, hOR.rootBuf_eq ▸ hcR, hCF.trans (hOR.rootBuf_eq ▸ hFR)⟩⟩
    | extIn _ _ hInR => exact absurd (List.mem_of_getElem? hInR.input_at) (hLP.hRootSym ▸ hbSym ▸ (aw.outRootMut (List.mem_of_getElem? ho)).1)
    | constBuf _ _ hCR => have h := hCR.rootBacking_eq; rw [hRB] at h; cases h

private theorem afterWrite_heapFrame (aw : AfterWriteCtx) : HeapFrame aw.ctx.outBufs aw.ctx.st₀.heap aw.h' := by
  constructor
  · intro id a hNotOut hg0; refine aw.hWF.sameOutside id a (fun hm => ?_) (aw.hInv.hFrame.1 id a hNotOut hg0)
    obtain ⟨ob, hob, hbk⟩ := mem_filterMap_allocId? hm; obtain ⟨_, ob0, hob0, hbk0, _⟩ := aw.initAlloc_extOut hob hbk hg0
    exact hNotOut (List.mem_filterMap.mpr ⟨ob0, List.mem_of_getElem? hob0, by simp [BufferVal.allocId?, BufBacking.allocId?, hbk0]⟩)
  · intro ob0 id a0 hob0 hbk0 hg0; obtain ⟨aSt, hgSt, hD1, hE1, hS1, hA1, hC1⟩ := aw.hInv.hFrame.2 ob0 id a0 hob0 hbk0 hg0
    by_cases hInMod : id ∈ aw.outBufs.filterMap BufferVal.allocId?
    · obtain ⟨ob, hob, hbk⟩ := mem_filterMap_allocId? hInMod
      obtain ⟨a', hg', hD2, hE2, hS2, hA2, hC2⟩ := aw.hWF.alloc_upd ob id aSt hob hbk hgSt
      refine ⟨a', hg', hD2.trans hD1, hE2.trans hE1, hS2.trans hS1, hA2.trans hA1, fun key hNotW => ?_⟩
      rw [hC2 key (fun ⟨ob', hob', hbk', _, c', hc', hKey⟩ => ?_), hC1 key hNotW]
      obtain ⟨_, ob0', hob0', hbk0', hToC⟩ := aw.initAlloc_extOut hob' hbk' hg0; obtain ⟨c0', hc0', hMapEq⟩ := hToC c' hc'
      exact hNotW ⟨ob0', List.mem_of_getElem? hob0', hbk0',
        nonEmpty_of_contains (aw.ctx.outBuf_nonBroadcast ob0' (List.mem_of_getElem? hob0')) hc0', c0', hc0', by rw [← hMapEq, ← hD1]; exact hKey⟩
    · exact ⟨aSt, aw.hWF.sameOutside id aSt hInMod hgSt, hD1, hE1, hS1, hA1, hC1⟩

private theorem afterWrite_writtenCanon (aw : AfterWriteCtx) {k : Nat} {o : FuncOutput} {curB : BufferVal} {outMB : MathBuf}
    (ho : aw.sf.orig.outputs[k]? = some o) (hcur : aw.outBufs[k]? = some curB) (hmb : aw.ctx.valMap o.buffer = some outMB) {c : Coord} (hc : curB.ContainsCoord c) :
    aw.h'.readBuf curB c = outMB.data c ∧ outMB.data c = outMB.data (canonCoord curB.rank c) := by
  have hCM : CoordMapInRange curB := by
    obtain ⟨o', ho', hCls⟩ := aw.classifyOut hcur; rw [ho, Option.some.injEq] at ho'; subst o'
    rcases hCls with ⟨_, _, _, _, hEO⟩ | ⟨b, info, hfb, hbSym, _, _, hLv, rfl⟩
    · exact hEO.coordMapInRange
    · exact (aw.hInv.hLiveProps b info (hbSym ▸ hfb) hLv).hCurCM
  have hAg : ∀ d < curB.rank, (canonCoord curB.rank c).getD d 0 = c.getD d 0 := fun d hd => canonCoord_getD hd c
  have h1 := aw.hWritten k o curB outMB ho hcur hmb c hc
  exact ⟨h1, by rw [← h1, ← readBuf_congr aw.h' hCM hAg, aw.hWritten k o curB outMB ho hcur hmb _ ((ContainsCoord_congr curB hAg).mpr hc)]⟩

private theorem AfterWriteCtx.writtenHit_decode (aw : AfterWriteCtx) {buf : BufferVal} {c : Coord} {id : AllocId} {aSt : Alloc}
    (hc : buf.ContainsCoord c) (hbk : buf.backing = .alloc id) (hgSt : aw.st.heap.get? id = some aSt)
    (hInW : CellInWrittenRegion aw.outBufs id aSt.dims (foldCoord aSt.dims (buf.toAllocCoord c))) :
    ∃ (kW : Nat) (oW : FuncOutput) (obW : BufferVal) (mbW : MathBuf) (cW : Coord),
      aw.sf.orig.outputs[kW]? = some oW ∧ aw.outBufs[kW]? = some obW ∧ aw.ctx.valMap oW.buffer = some mbW ∧ obW.backing = .alloc id ∧ obW.ContainsCoord cW ∧
      foldCoord aSt.dims (obW.toAllocCoord cW) = foldCoord aSt.dims (buf.toAllocCoord c) ∧ aw.h'.readBuf buf c = mbW.data (canonCoord obW.rank cW) ∧
      OutCls aw.ctx aw.r aw.env aw.live aw.done aw.st aw.sf.orig oW obW := by
  rcases hInW with ⟨obW, hobW, hbkW, _, cW, hcW, hFoldEq⟩; obtain ⟨a', hg', hD', _⟩ := aw.hWF.alloc_upd obW id aSt hobW hbkW hgSt
  obtain ⟨kW, hkW, hgkW⟩ := List.getElem_of_mem hobW; have hGetW : aw.outBufs[kW]? = some obW := by rw [List.getElem?_eq_getElem hkW, hgkW]
  obtain ⟨oW, hoW, hClsW⟩ := aw.classifyOut hGetW
  obtain ⟨mbW, hmbW⟩ := aw.ctx.valMap_some_of_used (Or.inr (Or.inr (Or.inr (by
    rw [(findProducer?_some_iff aw.ctx.ha.resolved_valid.all_out_bufs_nodup).mpr ⟨aw.hfMem, oW, List.mem_of_getElem? hoW, rfl⟩]; rfl))))
  obtain ⟨hWrW, hCanW⟩ := afterWrite_writtenCanon aw hoW hGetW hmbW hcW
  exact ⟨kW, oW, obW, mbW, cW, hoW, hGetW, hmbW, hbkW, hcW, hFoldEq,
    by rw [readBuf_eq_of_same_slot hc hcW hbk hbkW hg' (by rw [hD']; exact hFoldEq.symm), hWrW, hCanW], hClsW⟩

private theorem afterWrite_live_eq_extOut (aw : AfterWriteCtx) {b : BufferExpr} {info : LiveBufInfo} {mb mbOut : MathBuf}
    {ob0 : BufferVal} {j : Nat} {v : Var} {dims : List DimVal} {cLive cOut : Coord}
    (hfb : aw.ctx.spec.findBuffer? b.sym = some b) (hLv : aw.live b.sym = some info) (hmb : aw.ctx.valMap b.sym = some mb)
    (hj : aw.ctx.spec.outputs[j]? = some v) (hmbOut : aw.ctx.valMap v = some mbOut) (hRootSym : info.rootSym = v) (hRootBuf : info.rootBuf = ob0)
    (hInj : InjectiveStorage ob0 dims) (hcFull : info.fullBuf.ContainsCoord cLive) (hcOut : ob0.ContainsCoord cOut)
    (hFold : foldCoord dims (info.fullBuf.toAllocCoord cLive) = foldCoord dims (ob0.toAllocCoord cOut)) :
    mb.data (canonCoord info.curBuf.rank cLive) = mbOut.data (canonCoord ob0.rank cOut) ∧
    mb.data (canonCoord b.dims.length cLive) = mbOut.data (canonCoord ob0.rank cOut) := by
  have hLP := aw.hInv.hLiveProps b info hfb hLv; have hMutV := aw.ctx.isMutableRoot_of_extOut (List.mem_of_getElem? hj)
  rw [IsMutableRoot, findRoot_of_parentOf?_none (aw.ctx.extOut_unaliased (List.mem_of_getElem? hj))] at hMutV
  have hMut := hLP.hMutable (hRootSym ▸ hMutV.1) (hRootSym ▸ hMutV.2); obtain ⟨_, hcR, hFR⟩ := hLP.hFullToRoot cLive hcFull; rw [hFR, hRootBuf] at hFold
  have hToREq : info.toRoot cLive = canonCoord ob0.rank cOut := coord_eq_of_len_getD (by rw [hMut.toRoot_len, hRootBuf, canonCoord_length])
    (fun d hd => by rw [canonCoord_length] at hd; rw [canonCoord_getD hd]; exact hInj (info.toRoot cLive) cOut (hRootBuf ▸ hcR) hcOut hFold d hd)
  have hEq : mb.data (canonCoord b.dims.length cLive) = mbOut.data (canonCoord ob0.rank cOut) := by
    rw [(hLP.hTreeVal mb mbOut hmb (hRootSym ▸ hmbOut)).mut_notFwdPad (aw.ctx.not_fwdPad_of_extOut_root (hLP.hRootSym.symm.trans hRootSym) (List.mem_of_getElem? hj))
      (hRootSym ▸ hMutV.1) (hRootSym ▸ hMutV.2) cLive hcFull, hToREq]
  exact ⟨hMut.cur_rank ▸ hEq, hEq⟩

private theorem afterWrite_extOutHitVal (aw : AfterWriteCtx) {j : Nat} {v : Var} {ob0 : BufferVal} {mb : MathBuf}
    {id0 : AllocId} {a0 aSt : Alloc} (hj : aw.ctx.spec.outputs[j]? = some v) (hob0 : aw.ctx.outBufs[j]? = some ob0)
    (hmb : aw.ctx.valMap v = some mb) (hId0 : ob0.backing = .alloc id0) (hg0 : aw.ctx.st₀.heap.get? id0 = some a0)
    (hgSt : aw.st.heap.get? id0 = some aSt) (hD1 : aSt.dims = a0.dims) {c : Coord} (hcOb0 : ob0.ContainsCoord c)
    (hInW : CellInWrittenRegion aw.outBufs id0 aSt.dims (foldCoord aSt.dims (ob0.toAllocCoord c))) :
    aw.h'.readBuf ob0 c = mb.data (canonCoord ob0.rank c) := by
  obtain ⟨_, oW, obW, mbW, cW, hoW, _, hmbW, hbkW, hcW, hFoldEq, hRd, hClsW⟩ := aw.writtenHit_decode hcOb0 hId0 hgSt hInW; rw [hRd]
  rcases hClsW with ⟨jW, ob0W, hjW, hob0W, hEOW⟩ | ⟨bW, infoW, hfbW, hbSymW, _, _, hLvW, rfl⟩
  · obtain ⟨hBkEqW, hc0W, hMapEqW⟩ := hEOW.toBase cW hcW
    have : jW = j := by by_contra hne; exact aw.ctx.outOut_disjoint jW j ob0W ob0 id0 hne hob0W hob0 (hBkEqW.symm.trans hbkW) hId0
    subst this; rw [hob0, Option.some.injEq] at hob0W; subst ob0W; rw [hj, Option.some.injEq] at hjW; rw [← hjW, hmb, Option.some.injEq] at hmbW; subst mbW
    rw [canonCoord_eq_of_getD hEOW.rank_eq (aw.ctx.outBuf_injective ob0 (List.mem_of_getElem? hob0) id0 a0 hId0 hg0 cW c hc0W hcOb0
      (by rw [← hMapEqW, ← hD1]; exact hFoldEq))]
  · have hLPW := aw.hInv.hLiveProps bW infoW (hbSymW ▸ hfbW) hLvW; obtain ⟨hBkCW, hcFW, hMapCFW⟩ := hLPW.hCurToFull cW hcW
    have hRBW : infoW.rootBacking = .alloc id0 := hBkCW.symm.trans hbkW
    cases hLPW.hRoot with
    | internal _ _ id' hIR =>
      have hEq := hIR.rootBacking_eq; rw [hRBW, BufBacking.alloc.injEq] at hEq; subst id'
      have := (List.getElem?_eq_some_iff.mp hg0).1; have := hIR.id_ge; omega
    | extOut jW ob0W hOR =>
      have : jW = j := by by_contra hne; exact aw.ctx.outOut_disjoint jW j ob0W ob0 id0 hne hOR.outBuf_at hob0 (hOR.rootBacking_eq.symm.trans hRBW) hId0
      subst this; have hob0W := hOR.outBuf_at; rw [hob0, Option.some.injEq] at hob0W; subst ob0W
      have hjW := hOR.output_at; rw [hj, Option.some.injEq] at hjW; subst hjW
      exact (afterWrite_live_eq_extOut aw (hbSymW ▸ hfbW) hLvW (hbSymW ▸ hmbW) hj hmb rfl hOR.rootBuf_eq
        (aw.ctx.outBuf_injective ob0 (List.mem_of_getElem? hob0) id0 a0 hId0 hg0) hcFW hcOb0 (by rw [← hMapCFW, ← hD1]; exact hFoldEq)).1
    | extIn _ _ hInR => exact absurd (List.mem_of_getElem? hInR.input_at) (hLPW.hRootSym ▸ hbSymW ▸ (aw.outRootMut (List.mem_of_getElem? hoW)).1)
    | constBuf _ _ hCR => have h := hCR.rootBacking_eq; rw [hRBW] at h; cases h

private theorem afterWrite_extOut (aw : AfterWriteCtx) (j : Nat) (v : Var) (ob0 curOb : BufferVal)
    (hj : aw.ctx.spec.outputs[j]? = some v) (hob0 : aw.ctx.outBufs[j]? = some ob0) (hEO : ExtOutValid aw.ctx aw.r aw.env aw.done aw.st v ob0 curOb)
    (mb : MathBuf) (hmb : aw.ctx.valMap v = some mb) (c : Coord) (hcOb0 : ob0.ContainsCoord c)
    (hDone' : afterWriteDone aw.ctx aw.live aw.sf.orig aw.eOutBoxesR aw.done v c) :
    aw.h'.readBuf ob0 c = mb.data c ∧ mb.data c = mb.data (canonCoord ob0.rank c) := by
  rcases hDone' with ⟨hOld, _⟩ | ⟨k, o, eobR, ho, heobR, hoV, hcE⟩
  · obtain ⟨hOldRd, hOldCan⟩ := hEO.done_ok mb hmb c hcOb0 hOld
    obtain ⟨id0, a0, aSt, hId0, hg0, hgSt, hD1⟩ := aw.hInv.extOut_alloc (List.mem_of_getElem? hob0) hcOb0
    by_cases hHit : CellInWrittenRegion aw.outBufs id0 aSt.dims (foldCoord aSt.dims (ob0.toAllocCoord c))
    · exact ⟨(afterWrite_extOutHitVal aw hj hob0 hmb hId0 hg0 hgSt hD1 hcOb0 hHit).trans hOldCan.symm, hOldCan⟩
    · rw [readBuf_eq_of_heapWrittenFrame_not_hit aw.hWF hcOb0 hId0 hgSt hHit]; exact ⟨hOldRd, hOldCan⟩
  · have hGetK := aw.outBuf_at_of_env ho (hoV ▸ hEO.env_lookup); have hcCur := (aw.hOutDom k o curOb eobR ho hGetK heobR c).mpr hcE
    obtain ⟨hBkEq, _, hMapEq⟩ := hEO.toBase c hcCur; obtain ⟨hWr, hCan⟩ := afterWrite_writtenCanon aw ho hGetK (hoV.symm ▸ hmb) hcCur
    rw [readBuf_view_eq aw.h' hcCur hBkEq hcOb0 hMapEq] at hWr; exact ⟨hWr, hEO.rank_eq ▸ hCan⟩

private theorem afterWrite_rootBuf_cases (aw : AfterWriteCtx) {b : BufferExpr} {info : LiveBufInfo} {id : AllocId}
    (hfb : aw.ctx.spec.findBuffer? b.sym = some b) (hLv : aw.live b.sym = some info) (hNI : info.rootSym ∉ aw.ctx.spec.inputs) (hRB : info.rootBacking = .alloc id) :
    (∃ rb rInfo, aw.ctx.spec.findBuffer? info.rootSym = some rb ∧ IsInternalBuf aw.ctx.spec rb ∧
       aw.live info.rootSym = some rInfo ∧ info.rootBuf = rInfo.sharedBuf) ∨
    (∃ (j : Nat) (ob0 : BufferVal), aw.ctx.spec.outputs[j]? = some info.rootSym ∧ aw.ctx.outBufs[j]? = some ob0 ∧ info.rootBuf = ob0) := by
  cases (aw.hInv.hLiveProps b info hfb hLv).hRoot with
  | internal rb rInfo _ hIR => exact Or.inl ⟨rb, rInfo, hIR.findBuffer, hIR.isInternal, hIR.live_root, hIR.rootBuf_eq⟩
  | extOut j ob0 hOR => exact Or.inr ⟨j, ob0, hOR.output_at, hOR.outBuf_at, hOR.rootBuf_eq⟩
  | extIn _ _ hInR => exact absurd (List.mem_of_getElem? hInR.input_at) hNI
  | constBuf _ _ hCR => have h := hCR.rootBacking_eq; rw [hRB] at h; cases h

private theorem afterWrite_liveHitVal (aw : AfterWriteCtx) {b : BufferExpr} {info : LiveBufInfo} {mb : MathBuf} {id : AllocId} {aSt : Alloc}
    (hfb : aw.ctx.spec.findBuffer? b.sym = some b) (hLv : aw.live b.sym = some info) (hmb : aw.ctx.valMap b.sym = some mb)
    (hRootNI : info.rootSym ∉ aw.ctx.spec.inputs) (hRootNC : ∀ rb, aw.ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true)
    (hStFolds : ∀ d fi, aw.ctx.fp.dimFoldAt info.rootSym d = some fi → fi.loopRef = aw.ctx.ap.resolved.storeAt info.rootSym)
    (hRB : info.rootBacking = .alloc id) (hgSt : aw.st.heap.get? id = some aSt) (hDSt : aSt.dims = info.allocDims)
    {c : Coord} (hcFull : info.fullBuf.ContainsCoord c) (hInW : CellInWrittenRegion aw.outBufs id aSt.dims (foldCoord aSt.dims (info.fullBuf.toAllocCoord c))) :
    aw.h'.readBuf info.fullBuf c = mb.data (canonCoord b.dims.length c) := by
  have hv := aw.ctx.ha.resolved_valid; have hLP := aw.hInv.hLiveProps b info hfb hLv; have hMut := hLP.hMutable hRootNI hRootNC
  obtain ⟨hBkFull, hcRoot, hMapRoot⟩ := hLP.hFullToRoot c hcFull
  obtain ⟨kW, oW, obW, mbW, cW, hoW, hGetW, hmbW, hbkW, hcW, hFoldEq, hRd, hClsW⟩ := aw.writtenHit_decode hcFull (hBkFull.trans hRB) hgSt hInW
  rw [hRd]; have hRootInj := aw.hInv.rootBuf_inj_of_storeAt_folds hfb hLv hRootNI hRootNC hStFolds
  have hSameR := aw.sameRoot_of_hit hfb hLv hRB hGetW hbkW hoW; have hRootCases := afterWrite_rootBuf_cases aw hfb hLv hRootNI hRB; rw [hDSt] at hFoldEq
  rcases hClsW with ⟨jW, ob0W, hjW, hob0W, hEOW⟩ | ⟨bW, infoW, hfbW, hbSymW, _, _, hLvW, rfl⟩
  · obtain ⟨_, hc0W, hMapEqW⟩ := hEOW.toBase cW hcW
    have hRootEqOW : info.rootSym = oW.buffer := hSameR.symm.trans (findRoot_of_parentOf?_none (aw.ctx.extOut_unaliased (List.mem_of_getElem? hjW)))
    have hRootBufEq : info.rootBuf = ob0W := by
      rcases hRootCases with ⟨rb1, _, hfrb1, hInt1, _, _⟩ | ⟨j', ob0', hj', hob0', hRB'⟩
      · exact absurd (by rw [((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb1).2, hRootEqOW]; exact List.mem_of_getElem? hjW) hInt1.notOutput
      · have := nodup_getElem?_inj (List.nodup_append.mp hv.ext_nodup).2.1 hj' (hRootEqOW ▸ hjW); subst this
        rw [hob0W, Option.some.injEq] at hob0'; exact hRB'.trans hob0'.symm
    rw [hEOW.rank_eq]
    exact (afterWrite_live_eq_extOut aw hfb hLv hmb hjW hmbW hRootEqOW hRootBufEq (hRootBufEq ▸ hRootInj) hcFull hc0W (by rw [← hMapEqW]; exact hFoldEq.symm)).2.symm
  · have hLPW := aw.hInv.hLiveProps bW infoW (hbSymW ▸ hfbW) hLvW
    obtain ⟨hBkCW, hcFW, hMapCFW⟩ := hLPW.hCurToFull cW hcW; obtain ⟨_, hcRW, hMapFRW⟩ := hLPW.hFullToRoot cW hcFW
    have hRBW : infoW.rootBacking = .alloc id := hBkCW.symm.trans hbkW; have hRootSymEq : infoW.rootSym = info.rootSym := hLPW.hRootSym.trans (hbSymW ▸ hSameR)
    have hRootBufEq : infoW.rootBuf = info.rootBuf := by
      rcases hRootCases with ⟨rb1, rInfo1, hfrb1, hInt1, hLvR1, hRB1⟩ | ⟨j1, ob01, hj1, hob01, hRB1⟩ <;>
        rcases afterWrite_rootBuf_cases aw (hbSymW ▸ hfbW) hLvW (hRootSymEq ▸ hRootNI) hRBW with
          ⟨rb2, rInfo2, hfrb2, hInt2, hLvR2, hRB2⟩ | ⟨j2, ob02, hj2, hob02, hRB2⟩
      · rw [hRootSymEq, hLvR1, Option.some.injEq] at hLvR2; subst rInfo2; exact hRB2.trans hRB1.symm
      · exact absurd (by rw [((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb1).2, ← hRootSymEq]; exact List.mem_of_getElem? hj2) hInt1.notOutput
      · exact absurd (by rw [((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb2).2, hRootSymEq]; exact List.mem_of_getElem? hj1) hInt2.notOutput
      · have := nodup_getElem?_inj (List.nodup_append.mp hv.ext_nodup).2.1 (hRootSymEq ▸ hj2) hj1; subst this
        rw [hob01, Option.some.injEq] at hob02; subst ob02; exact hRB2.trans hRB1.symm
    have hMutW := hLPW.hMutable (hRootSymEq ▸ hRootNI) (hRootSymEq ▸ hRootNC); rw [hMapCFW, hMapFRW, hMapRoot, hRootBufEq] at hFoldEq
    have hToREq : infoW.toRoot cW = info.toRoot c := coord_eq_of_len_getD (by rw [hMutW.toRoot_len, hMut.toRoot_len, hRootBufEq])
      (fun d hd => hRootInj (infoW.toRoot cW) (info.toRoot c) (hRootBufEq ▸ hcRW) hcRoot hFoldEq d (by rw [← hMut.toRoot_len c]; exact hd))
    obtain ⟨mbRoot, hmbRoot⟩ : ∃ mbRoot, aw.ctx.valMap info.rootSym = some mbRoot := by
      rcases hRootCases with ⟨rb, _, hfrb, hIntR, _, _⟩ | ⟨_, _, hjR, _, _⟩
      · exact aw.ctx.valMap_some_of_used (Or.inr (Or.inr (Or.inr (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb).2 ▸ hIntR.hasProducer))))
      · exact aw.ctx.valMap_some_of_used (Or.inr (Or.inl (List.mem_of_getElem? hjR)))
    by_cases hSymEq : bW.sym = b.sym
    · rw [hSymEq, hLv, Option.some.injEq] at hLvW; subst infoW; have : bW = b := Option.some.inj ((hbSymW ▸ hfbW).symm.trans (hSymEq.symm ▸ hfb))
      subst bW; rw [← hbSymW, hmb, Option.some.injEq] at hmbW; subst mbW; rw [canonCoord_eq_of_getD hMutW.cur_rank (hMut.toRoot_inj cW c hToREq)]
    · let notFP (v : Var) := ∀ p tr, aw.ctx.al.forest.parentOf? v = some (p, tr) → ¬ (tr.isForward = true ∧ tr.isPadded = true)
      by_cases hFPW : notFP bW.sym
      · rw [hMutW.cur_rank, (hLPW.hTreeVal mbW mbRoot (hbSymW ▸ hmbW) (hRootSymEq ▸ hmbRoot)).mut_notFwdPad
          hFPW (hRootSymEq ▸ hRootNI) (hRootSymEq ▸ hRootNC) cW hcFW, hToREq]
        by_cases hFPB : notFP b.sym
        · exact ((hLP.hTreeVal mb mbRoot hmb hmbRoot).mut_notFwdPad hFPB hRootNI hRootNC c hcFull).symm
        · dsimp only [notFP] at hFPB; push Not at hFPB; obtain ⟨pB, trB, hParB, hFwdB, hPadB⟩ := hFPB
          obtain ⟨rInfo, hLvR, hTVB⟩ := (hLP.hTreeVal mb mbRoot hmb hmbRoot).fwdPad pB trB hParB hFwdB hPadB
          exact (hTVB c hcFull (hToREq ▸ hLPW.hInRootOrig rInfo (hRootSymEq.symm ▸ hLvR) hFPW cW hcFW)).symm
      · dsimp only [notFP] at hFPW; push Not at hFPW; obtain ⟨pW, trW, hParW, hFwdW, hPadW⟩ := hFPW
        have hMemW := (parentOf?_eq_some_iff aw.ctx.hal.parentOf_nodup).mp hParW
        have hNotFPB : notFP b.sym := fun pB trB hParB ⟨_, hPadB⟩ => by
          have hMemB := (parentOf?_eq_some_iff aw.ctx.hal.parentOf_nodup).mp hParB
          exact hSymEq (aw.ctx.hal.tree_at_most_one_padded bW.sym pW trW b.sym pB trB hMemW hMemB
            (by rw [← (aw.ctx.hal.acyclic _ _ _ hMemW).2, ← (aw.ctx.hal.acyclic _ _ _ hMemB).2, hbSymW, hSameR, hLP.hRootSym]) hPadW hPadB)
        obtain ⟨rInfo, hLvR, hTVW⟩ := (hLPW.hTreeVal mbW mbRoot (hbSymW ▸ hmbW) (hRootSymEq ▸ hmbRoot)).fwdPad pW trW hParW hFwdW hPadW
        rw [hMutW.cur_rank, hTVW cW hcFW (hToREq.symm ▸ hLP.hInRootOrig rInfo (hRootSymEq ▸ hLvR) hNotFPB c hcFull),
            hToREq, (hLP.hTreeVal mb mbRoot hmb hmbRoot).mut_notFwdPad hNotFPB hRootNI hRootNC c hcFull]

private theorem afterWrite_folded_hit_absurd (aw : AfterWriteCtx) {b : BufferExpr} {info : LiveBufInfo} {id : AllocId} {aSt : Alloc} {c : Coord}
    (hfb : aw.ctx.spec.findBuffer? b.sym = some b) (hLv : aw.live b.sym = some info) (hNI : info.rootSym ∉ aw.ctx.spec.inputs)
    (hNC : ∀ rb, aw.ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true) (hRB : info.rootBacking = .alloc id)
    (hDSt : aSt.dims = info.allocDims) (hHasF : hasAnyFold aw.ctx.fp info.rootSym = true)
    (hHit : CellInWrittenRegion aw.outBufs id aSt.dims (foldCoord aSt.dims (info.fullBuf.toAllocCoord c)))
    (hSlotGuard : (∃ (k : Nat) (o : FuncOutput), aw.sf.orig.outputs[k]? = some o ∧ aw.ctx.al.forest.findRoot o.buffer = info.rootSym) →
      b.sym = info.rootSym ∧ ∀ cW, info.curBuf.ContainsCoord cW → foldCoord info.allocDims c ≠ foldCoord info.allocDims cW) : False := by
  have hLP := aw.hInv.hLiveProps b info hfb hLv; rcases hHit with ⟨obW, hobW, hbkW, _, cW, hcW, hFoldEq⟩
  obtain ⟨kW, hkW, hgkW⟩ := List.getElem_of_mem hobW; have hGetW : aw.outBufs[kW]? = some obW := by rw [List.getElem?_eq_getElem hkW, hgkW]
  obtain ⟨oW, hoW, _⟩ := aw.classifyOut hGetW; have hSameR := aw.sameRoot_of_hit hfb hLv hRB hGetW hbkW hoW
  obtain ⟨hBSelf, hDisjW⟩ := hSlotGuard ⟨kW, oW, hoW, hSameR⟩
  have hObWEqCur : obW = info.curBuf := Option.some.inj (hGetW.symm.trans (aw.outBuf_at_of_env hoW
    (((aw.out_eq_root_of_folded (List.mem_of_getElem? hoW) hSameR hHasF).trans hBSelf.symm) ▸ hLP.hEnvCur)))
  rw [hObWEqCur] at hcW hFoldEq; have hMutB := hLP.hMutable hNI hNC; obtain ⟨hFullId, hCurId, _⟩ := hMutB.self_root hBSelf
  have hAllocLen : info.allocDims.length = b.dims.length := by
    cases hLP.hRoot with
    | internal rb _ _ hIR => have hfrb := hIR.findBuffer; rw [← hBSelf, hfb, Option.some.injEq] at hfrb; subst rb; exact hIR.sharedBuf_dims ▸ hIR.sharedBuf_rank
    | extOut _ _ hOR =>
      obtain ⟨b', hfb', hIntB, _⟩ := aw.hInv.hLiveSound b.sym info hLv
      rw [hfb, Option.some.injEq] at hfb'; subst b'; exact absurd (hBSelf ▸ List.mem_of_getElem? hOR.output_at) hIntB.notOutput
    | extIn _ _ hInR => exact absurd (List.mem_of_getElem? hInR.input_at) hNI
    | constBuf rb _ hCR => have := hNC rb hCR.findBuffer; simp [hCR.constant_eq] at this
  rw [hDSt, foldCoord_congr info.allocDims (fun d hd => toAllocCoord_identity_getD (hMutB.cur_rank ▸ hCurId) cW (by rw [hMutB.cur_rank, ← hAllocLen]; exact hd)),
      foldCoord_congr info.allocDims (fun d hd => toAllocCoord_identity_getD (hMutB.full_rank ▸ hFullId) c
        (by rw [hMutB.full_rank, ← hAllocLen]; exact hd))] at hFoldEq
  exact hDisjW cW hcW hFoldEq.symm

private theorem afterWrite_liveBuf_otherRoot (aw : AfterWriteCtx) {b : BufferExpr} {info : LiveBufInfo}
    (hfb : aw.ctx.spec.findBuffer? b.sym = some b) (hLv : aw.live b.sym = some info)
    (hOtherRoot : ∀ (k : Nat) (o : FuncOutput), aw.sf.orig.outputs[k]? = some o → aw.ctx.al.forest.findRoot o.buffer ≠ info.rootSym) :
    LiveBufValid aw.ctx aw.r aw.env aw.live (afterWriteDone aw.ctx aw.live aw.sf.orig aw.eOutBoxesR aw.done) { aw.st with heap := aw.h' } b info := by
  have hLP := aw.hInv.hLiveProps b info hfb hLv
  have hNotMod : ∀ id, info.rootBacking = .alloc id → id ∉ aw.outBufs.filterMap BufferVal.allocId? := by
    intro id hRB hm; obtain ⟨obM, hobM, hbkM⟩ := mem_filterMap_allocId? hm; obtain ⟨kM, hkM, hgkM⟩ := List.getElem_of_mem hobM
    have hGetM : aw.outBufs[kM]? = some obM := by rw [List.getElem?_eq_getElem hkM, hgkM]
    obtain ⟨oM, hoM, _⟩ := aw.classifyOut hGetM; exact hOtherRoot kM oM hoM (aw.sameRoot_of_hit hfb hLv hRB hGetM hbkM hoM)
  have hFullRB : ∀ id, info.fullBuf.backing = .alloc id → info.rootBacking = .alloc id := fun _ hbk => by rcases hLP.hFullBacking with h | h <;> grind
  exact hLP.withHeapUnchanged aw.hWF.allocs_le (fun id a hRB _ hg => ⟨a, aw.hWF.sameOutside id a (hNotMod id hRB) hg, rfl, rfl, rfl, rfl⟩)
    (heap_readBuf_of_sameOutside aw.hWF.sameOutside (fun id hbk => hNotMod id (hFullRB id hbk)) (fun id hbk => by
      have hLive := aw.hInv.live_alloc_isLive hfb hLv (hFullRB id hbk); cases hg : aw.st.heap.get? id <;> simp [Heap.isLive, hg] at hLive ⊢))
    (fun _ _ hD' => by rcases hD' with ⟨hOld, _⟩ | ⟨k, o, _, ho, _, hoB, _⟩; exact hOld; exact absurd (by rw [hoB, ← hLP.hRootSym]) (hOtherRoot k o ho))

private theorem afterWrite_liveBuf_sameRoot (aw : AfterWriteCtx) {b : BufferExpr} {info : LiveBufInfo}
    (hfb : aw.ctx.spec.findBuffer? b.sym = some b) (hLv : aw.live b.sym = some info)
    (hSameRoot : ∃ (k : Nat) (o : FuncOutput), aw.sf.orig.outputs[k]? = some o ∧ aw.ctx.al.forest.findRoot o.buffer = info.rootSym) :
    LiveBufValid aw.ctx aw.r aw.env aw.live (afterWriteDone aw.ctx aw.live aw.sf.orig aw.eOutBoxesR aw.done) { aw.st with heap := aw.h' } b info := by
  have hLP := aw.hInv.hLiveProps b info hfb hLv; obtain ⟨_, oR, hoR, hRootEq⟩ := hSameRoot
  obtain ⟨hNI, hNC⟩ := aw.outRootMut (List.mem_of_getElem? hoR); rw [hRootEq] at hNI hNC
  have hNotExtRo : ¬ (info.rootSym ∈ aw.ctx.spec.inputs ∨ ∃ rb, aw.ctx.spec.findBuffer? info.rootSym = some rb ∧ rb.constant.isSome = true) :=
    fun h => h.elim hNI (fun ⟨rb, hfrb, hCR⟩ => by have := hNC rb hfrb; cases h0 : rb.constant <;> simp [h0] at this hCR)
  refine { hLP with hRoot := ?_, hTreeVal := ?_, hValDone := ?_ }
  · exact match hLP.hRoot with
    | .extOut _ _ h => .extOut _ _ h | .extIn _ _ h => .extIn _ _ h | .constBuf _ _ h => .constBuf _ _ h
    | .internal rb rInfo id hIR => .internal rb rInfo id { hIR with id_lt := Nat.lt_of_lt_of_le hIR.id_lt aw.hWF.allocs_le, alloc_alive := (by
      obtain ⟨aSt, hgSt, hAlSt, hDSt, hESt, hSSt⟩ := hIR.alloc_alive
      by_cases hInM : id ∈ aw.outBufs.filterMap BufferVal.allocId?
      · obtain ⟨obM, hobM, hbkM⟩ := mem_filterMap_allocId? hInM
        obtain ⟨a', hg', hD', hE', hS', hAl', _⟩ := aw.hWF.alloc_upd obM id aSt hobM hbkM hgSt
        exact ⟨a', hg', hAl'.trans hAlSt, hD'.trans hDSt, hE'.trans hESt, hS'.trans hSSt⟩
      · exact ⟨aSt, aw.hWF.sameOutside id aSt hInM hgSt, hAlSt, hDSt, hESt, hSSt⟩) }
  · intro mb mbRoot hmb hmbRoot; have hTV := hLP.hTreeVal mb mbRoot hmb hmbRoot
    exact { mut_notFwdPad := hTV.mut_notFwdPad, extRo_all := fun _ h => absurd h hNotExtRo, extRo_box0 := fun _ h => absurd h hNotExtRo, fwdPad := hTV.fwdPad }
  · intro mb hmb; have hVD := hLP.hValDone mb hmb; refine { unfolded_cell := ?_, done_cell := ?_ }
    · intro hStFolds hNI' hNO hNC' c hcFull; obtain ⟨id, aSt, hRB, hgSt, hDSt⟩ := aw.hInv.mutAlloc hfb hLv hNI' hNC' hcFull
      by_cases hHit : CellInWrittenRegion aw.outBufs id aSt.dims (foldCoord aSt.dims (info.fullBuf.toAllocCoord c))
      · exact Or.inr (afterWrite_liveHitVal aw hfb hLv hmb hNI' hNC' hStFolds hRB hgSt hDSt hcFull hHit)
      · rw [readBuf_eq_of_heapWrittenFrame_not_hit aw.hWF hcFull ((hLP.hFullToRoot c hcFull).1.trans hRB) hgSt hHit]
        exact hVD.unfolded_cell hStFolds hNI' hNO hNC' c hcFull
    · intro c hcFull hDone'
      rcases hDone' with ⟨hOld, hSlotGuard⟩ | ⟨k, o, eobR, ho, heobR, hoB, hcE⟩
      · obtain ⟨hOldRd, hOldCan⟩ := hVD.done_cell c hcFull hOld; obtain ⟨id, aSt, hRB, hgSt, hDSt⟩ := aw.hInv.mutAlloc hfb hLv hNI hNC hcFull
        by_cases hHit : CellInWrittenRegion aw.outBufs id aSt.dims (foldCoord aSt.dims (info.fullBuf.toAllocCoord c))
        · by_cases hHasF : hasAnyFold aw.ctx.fp info.rootSym = true
          · exact False.elim (afterWrite_folded_hit_absurd aw hfb hLv hNI hNC hRB hDSt hHasF hHit (fun hOut => hSlotGuard b info hfb rfl hLv hOut hHasF))
          · have hStF : ∀ d fi, aw.ctx.fp.dimFoldAt info.rootSym d = some fi → fi.loopRef = aw.ctx.ap.resolved.storeAt info.rootSym :=
              fun d fi hDF => by rw [dimFoldAt_none_of_hasAnyFold_false (Bool.eq_false_iff.mpr hHasF) d] at hDF; cases hDF
            exact ⟨(afterWrite_liveHitVal aw hfb hLv hmb hNI hNC hStF hRB hgSt hDSt hcFull hHit).trans hOldCan.symm, hOldCan⟩
        · rw [readBuf_eq_of_heapWrittenFrame_not_hit aw.hWF hcFull ((hLP.hFullToRoot c hcFull).1.trans hRB) hgSt hHit]; exact ⟨hOldRd, hOldCan⟩
      · have hGetK := aw.outBuf_at_of_env ho (hoB ▸ hLP.hEnvCur); have hcCur := (aw.hOutDom k o info.curBuf eobR ho hGetK heobR c).mpr hcE
        obtain ⟨hBkC, _, hMapC⟩ := hLP.hCurToFull c hcCur; obtain ⟨hBkF, _, _⟩ := hLP.hFullToRoot c hcFull
        obtain ⟨hWr, hCan⟩ := afterWrite_writtenCanon aw ho hGetK (hoB.symm ▸ hmb) hcCur
        rw [← readBuf_view_eq aw.h' hcCur (hBkC.trans hBkF.symm) hcFull hMapC]; exact ⟨hWr, (hLP.hMutable hNI hNC).cur_rank ▸ hCan⟩

private theorem afterWrite_funcPostDone (aw : AfterWriteCtx) :
    FuncPostDone aw.ctx aw.r aw.live aw.env aw.sf.orig aw.done (afterWriteDone aw.ctx aw.live aw.sf.orig aw.eOutBoxesR aw.done) := by
  refine
    { preserved :=
        { nonLive := fun _ _ hNone hD => Or.inl ⟨hD, fun _ _ _ hv' hLv => by rw [← hv', hNone] at hLv; cases hLv⟩
          unfoldedOrOutside := fun b info _ hLvB hUnfOrNoProd c hD => Or.inl ⟨hD, fun b' info' _ hEq hLv' hOut hHasF => ?_⟩
          rootDisjointSlot := fun b info _ hLv hSelf c hD hDisj => Or.inl ⟨hD, fun b' info' _ hEq hLv' _ _ => by
            rw [← hEq, hLv, Option.some.injEq] at hLv'; subst info'; exact ⟨hEq ▸ hSelf, hDisj⟩⟩ }
      untouched := fun v c hNotOut hD => Or.inl ⟨hD, fun b info hfb' hv' hLv ⟨_, o, ho, hSameR⟩ hHasF => by
        rcases (hNotOut o (List.mem_of_getElem? ho)).2 (by rw [hv', ← (aw.hInv.hLiveProps b info hfb' hLv).hRootSym, hSameR]) with hF | hElim
        · rw [hSameR, hHasF] at hF; cases hF
        · have := aw.hNotElim o (List.mem_of_getElem? ho); rw [this] at hElim; cases hElim⟩
      outputs_done := fun o ho _ => ?_ }
  · exfalso; rw [← hEq, hLvB, Option.some.injEq] at hLv'; subst info'
    rcases hUnfOrNoProd with hUnf | hNoProd
    · rw [hUnf] at hHasF; cases hHasF
    · obtain ⟨_, o, ho, hSameR⟩ := hOut
      exact hNoProd aw.sf.orig ((findProducer?_some_iff aw.ctx.ha.resolved_valid.all_out_bufs_nodup).mpr
        ⟨aw.hfMem, o, List.mem_of_getElem? ho, aw.out_eq_root_of_folded (List.mem_of_getElem? ho) hSameR hHasF⟩) (aw.hComp.symm ▸ LoopNest.Ancestor.refl aw.r)
  · obtain ⟨k, hkO, hgkO⟩ := List.getElem_of_mem ho
    have hkOB : k < aw.outBoxesR.length := aw.hLenOBR.symm ▸ hkO; have hkER : k < aw.eOutBoxesR.length := aw.hLenER.symm ▸ hkOB
    exact ⟨aw.outBoxesR[k], aw.eOutBoxesR[k],
      (list_mapM_option_eq_some_iff.mp aw.hOBR).2 k o aw.outBoxesR[k] (by rw [List.getElem?_eq_getElem hkO, hgkO]) (List.getElem?_eq_getElem hkOB),
      aw.hEvR k aw.outBoxesR[k] aw.eOutBoxesR[k] (List.getElem?_eq_getElem hkOB) (List.getElem?_eq_getElem hkER),
      fun c hc => Or.inr ⟨k, o, aw.eOutBoxesR[k], by rw [List.getElem?_eq_getElem hkO, hgkO], List.getElem?_eq_getElem hkER, rfl, hc⟩⟩

/-- Unified post-write `SimInv` and `FuncPostDone` update shared by both `emitCall_sound` and
    `SimInv.afterCopyUpdate`, handling arbitrary Stage 3b alias trees (including backward aliases
    to external outputs, forward padded copies with grown roots, and folded ring buffers). -/
theorem SimInv.afterWrite {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} {h' : Heap}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hNotElim : ∀ o ∈ sf.orig.outputs, ctx.al.isEliminatedProducer o.buffer = false)
    {outBoxesR : List BoxExpr} {eOutBoxesR : List (List (Option Int × Option Int))}
    {outBufs : List BufferVal}
    (hOBR : sf.orig.outputs.mapM (fun o => ctx.fp.curBoundsAt r o.buffer) = some outBoxesR)
    (hLenOBR : outBoxesR.length = sf.orig.outputs.length)
    (hLenER : eOutBoxesR.length = outBoxesR.length)
    (hLkOut : lookupBuffers env (sf.orig.outputs.map (·.buffer)) = .ok outBufs)
    (hLenOut : outBufs.length = sf.orig.outputs.length)
    (hEvR : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
      outBoxesR[k]? = some ob → eOutBoxesR[k]? = some eob →
      evalPureBox ctx.opEnv.exprFns env ob = .ok eob)
    (hOutDom : ∀ (k : Nat) (o : FuncOutput) (curB : BufferVal) (eob : List (Option Int × Option Int)),
      sf.orig.outputs[k]? = some o → outBufs[k]? = some curB → eOutBoxesR[k]? = some eob →
      ∀ c : Coord, curB.ContainsCoord c ↔ MathBuf.CoordInOptBox eob c)
    (hWF : HeapWrittenFrame outBufs st.heap h')
    (hWritten : ∀ (k : Nat) (o : FuncOutput) (curB : BufferVal) (outMB : MathBuf),
      sf.orig.outputs[k]? = some o → outBufs[k]? = some curB → ctx.valMap o.buffer = some outMB →
      ∀ c : Coord, curB.ContainsCoord c → h'.readBuf curB c = outMB.data c) :
    ∃ done' : DonePred,
      SimInv ctx r env live done' { st with heap := h' } ∧
      FuncPostDone ctx r live env sf.orig done done' := by
  let aw : AfterWriteCtx := ⟨ctx, r, env, live, done, st, h', sf, outBoxesR, eOutBoxesR, outBufs,
    hInv, hLiveComp, hsf, hComp, hNotElim, hOBR, hLenOBR, hLenER, hLkOut, hLenOut, hEvR, hOutDom, hWF, hWritten⟩
  refine ⟨afterWriteDone ctx live sf.orig eOutBoxesR done, ?_, afterWrite_funcPostDone aw⟩
  refine hInv.withHeapFrame (Nat.le_trans hInv.hHeapLen hWF.allocs_le) (afterWrite_heapFrame aw) (afterWrite_extOut aw) (fun b info hfb hLv => ?_)
  by_cases hSameR : ∃ (k : Nat) (o : FuncOutput), sf.orig.outputs[k]? = some o ∧ ctx.al.forest.findRoot o.buffer = info.rootSym
  · exact afterWrite_liveBuf_sameRoot aw hfb hLv hSameR
  · exact afterWrite_liveBuf_otherRoot aw hfb hLv (fun k o ho hEq => hSameR ⟨k, o, ho, hEq⟩)

/-! ### Combined Soundness & Completeness of `emitFunc` for `.call` -/

private theorem heap_allocs_le_of_cb {outBufs : List BufferVal} {h₀ h₁ : Heap}
    (hCBAlloc : ∀ ob id a, ob ∈ outBufs → ob.backing = .alloc id → h₀.get? id = some a →
      ∃ a', h₁.get? id = some a' ∧ a'.dims = a.dims ∧ a'.elemSize = a.elemSize ∧ a'.storage = a.storage ∧
        a'.alive = a.alive ∧ ∀ key, ¬ CellInWrittenRegion outBufs id a.dims key → a'.cells key = a.cells key)
    (hCBSameOut : Heap.SameOutside (outBufs.filterMap BufferVal.allocId?) h₀ h₁) : h₀.allocs.length ≤ h₁.allocs.length := by
  by_cases h0 : h₀.allocs.length = 0
  · omega
  · have hDone : ∀ {a}, h₁.get? ⟨h₀.allocs.length - 1⟩ = some a → h₀.allocs.length ≤ h₁.allocs.length := fun hg' => by
      have hLt := (List.getElem?_eq_some_iff.mp hg').1; change h₀.allocs.length - 1 < _ at hLt; omega
    have hGetLast : h₀.get? ⟨h₀.allocs.length - 1⟩ = some (h₀.allocs[h₀.allocs.length - 1]'(by omega)) := List.getElem?_eq_getElem (by dsimp; omega)
    by_cases hInMod : ⟨h₀.allocs.length - 1⟩ ∈ outBufs.filterMap BufferVal.allocId?
    · obtain ⟨ob, hob, hbk⟩ := mem_filterMap_allocId? hInMod; obtain ⟨_, hg', _⟩ := hCBAlloc ob _ _ hob hbk hGetLast; exact hDone hg'
    · exact hDone (hCBSameOut _ _ hInMod hGetLast)

section EmitCallHelpers
variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}

private theorem emitCall_validArgs (hInv : SimInv ctx r env live done st) (hLiveComp : LiveCompAt ctx r live)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs) {opId : OpId} {origScalars : List Expr} {attrs : CallAttrs}
    (hk : sf.orig.kind = .call opId origScalars attrs) (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hNotElim : ∀ o ∈ sf.orig.outputs, ctx.al.isEliminatedProducer o.buffer = false)
    {inBufsC outBufsC : List BufferVal} (hLkOut : lookupBuffers env (sf.orig.outputs.map (·.buffer)) = .ok outBufsC)
    (hLenOutC : outBufsC.length = sf.orig.outputs.length) (hLenInC : inBufsC.length = sf.orig.inputs.length)
    (hInLive : ∀ b ∈ inBufsC, ∀ id, b.backing = .alloc id → st.heap.isLive id = true)
    (hInCls : ∀ (i : Nat) (ib : BufferVal) (sinp : SanitizedFuncInput), inBufsC[i]? = some ib → sf.inputs[i]? = some sinp → InCls ctx live sinp.orig.buffer ib) :
    ValidCallArgs sf.orig attrs inBufsC outBufsC st.heap := by
  have hSfP := ctx.ha.sanFuncs_props sf hsf; have hfMem := hSfP.orig_mem; have hCallTrees := ctx.hal.trees_call_pad_disjoint sf.orig hfMem; rw [hk] at hCallTrees
  refine ⟨hLenInC, hLenOutC, hInLive, ?_, ?_, ?_, ?_⟩
  · intro ob hob id hbk; obtain ⟨k, hkB, hgkB⟩ := List.getElem_of_mem hob
    obtain ⟨_, _, _, hbk', hK⟩ := hInv.outBuf_rootBacking_of_alloc hLiveComp hfMem hComp hLkOut hLenOutC (by rw [List.getElem?_eq_getElem hkB, hgkB]) hbk
    rcases hK with ⟨_, ob0, _, hob0, rfl⟩ | ⟨b, info, hfb, hLv, rfl⟩
    · exact ctx.outBuf_isLive hInv.hFrame (List.mem_of_getElem? hob0) hbk'
    · exact hInv.live_alloc_isLive (((findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfb).2 ▸ hfb) hLv hbk'
  · intro ob hob; obtain ⟨k, hkB, hgkB⟩ := List.getElem_of_mem hob
    obtain ⟨o, ho, hCls⟩ := hInv.classify_outBuf hLiveComp hfMem hComp hLkOut hLenOutC (by rw [List.getElem?_eq_getElem hkB, hgkB])
    rcases hCls with ⟨_, _, _, _, hEO⟩ | ⟨b, info, hfb, hbSym, _, hProd, hLv, rfl⟩
    · exact hEO.nonSelfAliased
    · exact (hInv.live_curBuf_nsa_and_inj (hbSym ▸ hfb) hLv hProd hComp (hbSym ▸ hNotElim o (List.mem_of_getElem? ho))).1
  · intro j₁ j₂ _ _ id hne ho₁ ho₂ _ _ hbk₁ hbk₂
    obtain ⟨fo₁, bk₁, hfo₁, hbk₁', hK1⟩ := hInv.outBuf_rootBacking_of_alloc hLiveComp hfMem hComp hLkOut hLenOutC ho₁ hbk₁
    obtain ⟨fo₂, bk₂, hfo₂, hbk₂', hK2⟩ := hInv.outBuf_rootBacking_of_alloc hLiveComp hfMem hComp hLkOut hLenOutC ho₂ hbk₂
    exact hInv.alloc_disj_of_root_ne (hCallTrees.1 j₁ j₂ fo₁ fo₂ hne hfo₁ hfo₂)
      (Or.inl (ctx.funcOut_root_mutable hfMem (List.mem_of_getElem? hfo₁) (hNotElim fo₁ (List.mem_of_getElem? hfo₁))).1) (Or.inr hK1) (Or.inr hK2) hbk₁' hbk₂'
  · intro i _ ib ob id hib hob _ _ hbkI hbkO; exfalso
    have hiO : i < sf.orig.inputs.length := hLenInC ▸ (List.getElem?_eq_some_iff.mp hib).1; have hiS : i < sf.inputs.length := hSfP.inputs_len.symm ▸ hiO
    have hOrigI := (hSfP.inputProps i sf.inputs[i] sf.orig.inputs[i] (List.getElem?_eq_getElem hiS) (List.getElem?_eq_getElem hiO)).orig_eq
    obtain ⟨fo, bkO, hfo, hbkO', hKO⟩ := hInv.outBuf_rootBacking_of_alloc hLiveComp hfMem hComp hLkOut hLenOutC hob hbkO
    have hRootNe : ctx.al.forest.findRoot sf.inputs[i].orig.buffer ≠ ctx.al.forest.findRoot fo.buffer :=
      hOrigI ▸ hCallTrees.2 sf.orig.inputs[i] (List.getElem_mem hiO) fo (List.mem_of_getElem? hfo)
    have hOutNI := (ctx.funcOut_root_mutable hfMem (List.mem_of_getElem? hfo) (hNotElim fo (List.mem_of_getElem? hfo))).1
    rcases hInCls i ib sf.inputs[i] hib (List.getElem?_eq_getElem hiS) with ⟨kI, hkI, hkB⟩ | ⟨_, _, _, _, rfl⟩ | ⟨bI, infoI, hfbI, _, hLvI, rfl⟩
    · exact hInv.alloc_disj_of_root_ne hRootNe (Or.inr hOutNI) (Or.inl ⟨kI, ib, hkI, hkB, rfl⟩) (Or.inr hKO) hbkI hbkO'
    · simp [BufferVal.ofConst] at hbkI
    · have hLPI := hInv.hLiveProps bI infoI (((findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfbI).2 ▸ hfbI) hLvI
      exact hInv.alloc_disj_of_root_ne hRootNe (Or.inr hOutNI) (Or.inr (Or.inr ⟨bI, infoI, hfbI, hLvI, rfl⟩))
        (Or.inr hKO) (by rcases hLPI.hFullBacking with h | h <;> grind) hbkO'

private theorem emitCall_totPre (cctx : CompleteCtx ctx) (hInv : SimInv ctx r env live done st)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs) {opSpec : OpSpec} {scalars : List Int} {outBoxesR : List BoxExpr} {eOutBoxesR : List OptBox}
    {inBufsC outBufsC : List BufferVal} (hOBR : sf.orig.outputs.mapM (fun o => ctx.fp.curBoundsAt r o.buffer) = some outBoxesR)
    (hLenER : eOutBoxesR.length = outBoxesR.length) (hLenOutC : outBufsC.length = sf.orig.outputs.length)
    (hEvR : EvBoxes ctx env outBoxesR eOutBoxesR) (hOutDom : OutDom sf.orig outBufsC eOutBoxesR)
    (hOpEq : ∀ (k : Nat) (o : FuncOutput) (curB : BufferVal), sf.orig.outputs[k]? = some o → outBufsC[k]? = some curB →
      ∀ c : Coord, curB.ContainsCoord c → ∃ outMB, ctx.valMap o.buffer = some outMB ∧ opSpec scalars (inBufsC.map (readMathBuf st.heap)) k c = outMB.data c) :
    ∀ (j : Nat) (ob : BufferVal), outBufsC[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
      ∀ c : Coord, ob.ContainsCoord c → (opSpec scalars (inBufsC.map (readMathBuf st.heap)) j c).isSome = true := by
  have hv := ctx.ha.resolved_valid; have hfMem := (ctx.ha.sanFuncs_props sf hsf).orig_mem
  have hMonoR := (slideAndFold_mono_reqBox ctx.ha ctx.hSan
    (analyze_mono_reqBox hv cctx.hRun ctx.hSan (fun v hvOut => by
      obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut
      exact ⟨ctx.outBufs[j]'(ctx.outBufs_len ▸ hj), buildSpecEnv_lookupBuf_out hv ctx.outBufs_len ctx.hRootEnv j v _
        (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem (ctx.outBufs_len ▸ hj))⟩) cctx.hReq).1
    cctx.hReq (fun s hs1 _ node hnd => by
      rw [loopNest_get?_eq hs1] at hnd; obtain ⟨⟨stp, hStp, _⟩, _⟩ := cctx.hLoopsPure node (List.mem_of_getElem? hnd); exact ⟨stp, hStp⟩)
    cctx.hSlide).1 r hInv.hr env hInv.hAg0 hInv.foldIntEnv
  intro j ob hob _ _ c hc
  have hjO : j < sf.orig.outputs.length := hLenOutC ▸ (List.getElem?_eq_some_iff.mp hob).1
  have ho : sf.orig.outputs[j]? = some sf.orig.outputs[j] := List.getElem?_eq_getElem hjO
  have hjOB : j < outBoxesR.length := (list_mapM_option_eq_some_iff.mp hOBR).1.symm ▸ hjO; have hjER : j < eOutBoxesR.length := hLenER.symm ▸ hjOB
  obtain ⟨outMB, hOutMB, hEq⟩ := hOpEq j sf.orig.outputs[j] ob ho hob c hc; rw [hEq]
  obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig hfMem sf.orig.outputs[j] (List.getElem_mem hjO)
  have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
  obtain ⟨mb', hmb', hDefB⟩ := cctx.hDef bo hboMem.1; rw [hboMem.2, hOutMB, Option.some.injEq] at hmb'; subst mb'
  have hDimSub := (hMonoR bo hboMem.1 (ctx.funcOut_notConst hfMem (List.getElem_mem hjO) hboMem)).2 outBoxesR[j]
    (hboMem.2 ▸ (list_mapM_option_eq_some_iff.mp hOBR).2 j _ _ ho (List.getElem?_eq_getElem hjOB))
  obtain ⟨_, hMapE⟩ := evalPureBox_getElem?_ok (hEvR j outBoxesR[j] eOutBoxesR[j] (List.getElem?_eq_getElem hjOB) (List.getElem?_eq_getElem hjER))
  have hcE := (hOutDom j _ ob eOutBoxesR[j] ho hob (List.getElem?_eq_getElem hjER) c).mp hc
  refine (hDefB c (fun d civ hGetC => ?_)).2; have hdLt : d < outBoxesR[j].length := hDimSub.1.symm ▸ (List.getElem?_eq_some_iff.mp hGetC).1
  obtain ⟨oi, hGetO, hEvIv⟩ := hMapE d outBoxesR[j][d] (List.getElem?_eq_getElem hdLt)
  obtain ⟨oi', hEvIv', hSub⟩ := hDimSub.2 d outBoxesR[j][d] civ (List.getElem?_eq_getElem hdLt) hGetC
  rw [hEvIv, Except.ok.injEq] at hEvIv'; subst oi'; obtain ⟨hLoC, hHiC⟩ := hcE d oi.1 oi.2 hGetO
  rcases hSub with ⟨lo, hi, h1, h2, _⟩ | ⟨hLoS, hHiS⟩
  · have := hLoC lo h1; have := hHiC hi h2; omega
  · obtain ⟨loA, h1, hle1⟩ := hLoS civ.min rfl; obtain ⟨hiA, h2, hle2⟩ := hHiS civ.max rfl
    exact ⟨Int.le_trans hle1 (hLoC loA h1), Int.le_trans (hHiC hiA h2) hle2⟩

end EmitCallHelpers

/-- **Combined soundness and (under `CompleteCtx`) completeness specification of `emitFunc` for `.call`**. -/
theorem emitCall_spec {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {opId : OpId} {origScalars : List Expr} {attrs : CallAttrs}
    (hk : sf.orig.kind = .call opId origScalars attrs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig) :
    StmtSpec ctx env st (emitFunc ctx.al sf)
      (fun st' => ∃ done' : DonePred,
        SimInv ctx r env live done' st' ∧
        FuncPostDone ctx r live env sf.orig done done' ∧
        st.heap.allocs.length ≤ st'.heap.allocs.length) := by
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).orig_mem
  have hNotElim : ∀ o ∈ sf.orig.outputs, ctx.al.isEliminatedProducer o.buffer = false := fun o ho => ctx.not_elim_of_call hfMem hk ho
  obtain ⟨outBoxesR, eOutBoxesR, outBufsC, hOBR, hLenOBR, hLenER, hLkOut, hLenOutC, hEvR, hOutDom⟩ := hInv.evalOutBoxes_at_r hLiveComp hsf hComp hNotElim
  obtain ⟨inBufsC, hLkIn, hLenInC, hInLive, hInCls, hInAgree⟩ := hInv.lookupCallInputs hLiveComp hsf hk hComp hPre
  obtain ⟨scalars, hEvSc, hOrigSc⟩ := hInv.evalCallScalars hsf hk
  obtain ⟨opSpec, cb, hOpSpec, hRtOp, hMatches, hResp, _⟩ := ctx.hRef.ops_refine sf.orig hfMem opId origScalars attrs hk
  obtain ⟨inMBs, hInMBLen, hInMBs, hKindSat⟩ := ctx.hValMap.2.2 sf.orig hfMem; rw [hk] at hKindSat
  obtain ⟨opSpec', scalars', hOpSpec', hOrigSc', hOutData⟩ := hKindSat
  rw [hOpSpec, Option.some.injEq] at hOpSpec'; subst opSpec'; rw [hOrigSc, Except.ok.injEq] at hOrigSc'; subst scalars'
  have hOpEq : ∀ (k : Nat) (o : FuncOutput) (curB : BufferVal), sf.orig.outputs[k]? = some o → outBufsC[k]? = some curB →
      ∀ c : Coord, curB.ContainsCoord c → ∃ outMB, ctx.valMap o.buffer = some outMB ∧ opSpec scalars (inBufsC.map (readMathBuf st.heap)) k c = outMB.data c := by
    intro k o curB ho hcur c hc; have hkER : k < eOutBoxesR.length := by have := (List.getElem?_eq_some_iff.mp ho).1; omega
    obtain ⟨outMB, hOutMB, hDataK⟩ := hOutData k o ho; refine ⟨outMB, hOutMB, ?_⟩
    rw [hResp ctx.rootEnv scalars hOrigSc (inBufsC.map (readMathBuf st.heap)) inMBs k o c ho (by simp [hLenInC]) hInMBLen
      (hInAgree hOBR hLenER hEvR inMBs hInMBLen hInMBs k o eOutBoxesR[k] ho (List.getElem?_eq_getElem hkER) c
        ((hOutDom k o curB eOutBoxesR[k] ho hcur (List.getElem?_eq_getElem hkER) c).mp hc))]
    exact (hDataK c).symm
  refine ⟨fun st' hEval => ?_, fun cctx => ?_⟩
  · unfold emitFunc at hEval; rw [hk] at hEval
    cases hEval with
    | @call_ok _ _ _ _ _ _ _ _ inBufs outBufs scalars0 cb0 h' hLkIn0 hLkOut0 hEvSc0 hOps0 hCB =>
      rw [hLkOut] at hLkOut0; cases hLkOut0; rw [hLkIn] at hLkIn0; cases hLkIn0; rw [hEvSc] at hEvSc0; cases hEvSc0; rw [hRtOp] at hOps0; cases hOps0
      obtain ⟨hCBPost, hCBAlloc, hCBSameOut⟩ := hMatches _ _ _ _ _ hCB; have hHeapLen' := heap_allocs_le_of_cb hCBAlloc hCBSameOut
      have hWritten : ∀ (k : Nat) (o : FuncOutput) (curB : BufferVal) (outMB : MathBuf),
          sf.orig.outputs[k]? = some o → outBufsC[k]? = some curB → ctx.valMap o.buffer = some outMB →
          ∀ c : Coord, curB.ContainsCoord c → h'.readBuf curB c = outMB.data c := by
        intro k o curB outMB ho hcur hmb c hc
        have ⟨hNN, hNE⟩ : curB.isNull = false ∧ curB.isEmpty = false := by
          obtain ⟨o', ho', hCls⟩ := hInv.classify_outBuf hLiveComp hfMem hComp hLkOut hLenOutC hcur; rw [ho, Option.some.injEq] at ho'; subst o'
          rcases hCls with ⟨_, ob0, _, hob0, hEO⟩ | ⟨b, info, hfb, hbSym, hInt, _, hLv, rfl⟩
          · obtain ⟨hBkEq, hc0, _⟩ := hEO.toBase c hc; obtain ⟨id0, _, _, hId0, _⟩ := hInv.extOut_alloc (List.mem_of_getElem? hob0) hc0
            exact ⟨by simp [BufferVal.isNull, hBkEq, hId0, BufBacking.isNone], nonEmpty_of_contains hEO.nonBroadcast hc⟩
          · have hLP := hInv.hLiveProps b info (hbSym ▸ hfb) hLv
            obtain ⟨hNI, hNC⟩ := ctx.root_mutable_of_not_elim hInt (hbSym ▸ hNotElim o (List.mem_of_getElem? ho))
            obtain ⟨hBkC, hcF, _⟩ := hLP.hCurToFull c hc
            obtain ⟨_, _, hRB, _, _⟩ := hInv.mutAlloc (hbSym ▸ hfb) hLv (hLP.hRootSym ▸ hNI) (hLP.hRootSym ▸ hNC) hcF
            exact ⟨by simp [BufferVal.isNull, hBkC, hRB, BufBacking.isNone],
              nonEmpty_of_contains (hLP.hMutable (hLP.hRootSym ▸ hNI) (hLP.hRootSym ▸ hNC)).cur_nonBroadcast hc⟩
        obtain ⟨outMB', hOutMB', hEq⟩ := hOpEq k o curB ho hcur c hc; rw [hmb, Option.some.injEq] at hOutMB'; subst outMB'; rw [hCBPost k curB hcur hNN hNE c hc, hEq]
      obtain ⟨done', hInv', hPost⟩ := hInv.afterWrite hLiveComp hsf hComp hNotElim hOBR hLenOBR hLenER hLkOut hLenOutC
        hEvR hOutDom { allocs_le := hHeapLen', sameOutside := hCBSameOut, alloc_upd := hCBAlloc } hWritten
      exact ⟨done', hInv', hPost, hHeapLen'⟩
  · unfold emitFunc; rw [hk]
    obtain ⟨opSpecC, cbC, hOpSpecC, hRtOpC, _, hTotal, _, _⟩ := cctx.hRefFull.ops_refine sf.orig hfMem opId origScalars attrs hk
    rw [hOpSpec, Option.some.injEq] at hOpSpecC; subst opSpecC; rw [hRtOp, Option.some.injEq] at hRtOpC; subst cbC
    have hValid := emitCall_validArgs hInv hLiveComp hsf hk hComp hNotElim hLkOut hLenOutC hLenInC hInLive hInCls
    have hTotPre := emitCall_totPre cctx hInv hsf hOBR hLenER hLenOutC hEvR hOutDom hOpEq
    obtain ⟨h', hCB⟩ := hTotal inBufsC outBufsC scalars st.heap hValid hTotPre
    exact ⟨{ st with heap := h' }, EvalStmtValid.call_ok hLkIn hLkOut hEvSc hRtOp hCB ⟨sf.orig, hfMem, origScalars, opSpec, hk, hOpSpec, hValid, hTotPre⟩⟩

/-- **Soundness of `emitFunc` for `.call`**. -/
theorem emitCall_sound {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st st' : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {opId : OpId} {origScalars : List Expr} {attrs : CallAttrs}
    (hk : sf.orig.kind = .call opId origScalars attrs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig)
    (hEval : EvalStmt ctx.rtEnv env st (emitFunc ctx.al sf) (.ok st')) :
    ∃ done' : DonePred,
      SimInv ctx r env live done' st' ∧
      FuncPostDone ctx r live env sf.orig done done' ∧
      st.heap.allocs.length ≤ st'.heap.allocs.length :=
  (emitCall_spec hInv hLiveComp hsf hk hComp hPre).sound st' hEval

/-- **Completeness / Progress of `emitFunc` for `.call`** (producing `EvalStmtValid` for `aliasInPlace`). -/
theorem emitCall_complete {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {opId : OpId} {origScalars : List Expr} {attrs : CallAttrs}
    (hk : sf.orig.kind = .call opId origScalars attrs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig) :
    ∃ st' : RuntimeState, EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env st (emitFunc ctx.al sf) (.ok st') :=
  (emitCall_spec hInv hLiveComp hsf hk hComp hPre).complete cctx

end Slinky.Builder
