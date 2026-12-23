/-
SimInv.afterRootAlloc, SimInv.afterFree, and SimInv.dropAliasView.
-/

module

public import Slinky.Builder.Soundness.ScopeDone

@[expose] public section

namespace Slinky.Builder

/-! #### Section 5b: `emitBufferDecl` & `scopeOwnedNodes` Soundness and Completeness -/

/-- `DonePreserved` preserves `ScopePreDone ctx r env done []`. -/
theorem ScopePreDone.preserve_done_nil {ctx : SimCtx} {r : LoopRef} {live : LiveMap}
    {env : Env} {done done' : DonePred}
    (hr : r < ctx.spec.loops.size)
    (hLiveSound : ∀ v info, live v = some info → ∃ b, ctx.spec.findBuffer? v = some b)
    (hLiveRoot : ∀ v info, live v = some info → info.rootSym = ctx.al.forest.findRoot v)
    (hPres : DonePreserved ctx r live done done')
    (hPre : ScopePreDone ctx r env done []) :
    ScopePreDone ctx r env done' [] := by
  have hv := ctx.ha.resolved_valid
  refine ⟨fun _ _ _ _ _ hMem => by simp at hMem, fun a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hMut hE => ?_⟩
  obtain ⟨ob, eob, hOb, hEv, hD⟩ := hPre.2 a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hMut hE
  refine ⟨ob, eob, hOb, hEv, fun x hx => ?_⟩
  cases hLv : live o.buffer with
  | none => exact hPres.nonLive o.buffer x hLv (hD x hx)
  | some info =>
    obtain ⟨b, hfb⟩ := hLiveSound o.buffer info hLv; have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hProdF₁ : ctx.spec.findProducer? o.buffer = some f₁ := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf₁, o, ho, rfl⟩
    obtain ⟨i1, i2, h1, h2, hlt⟩ := hIdx
    have hItNe : ScopeItem.childLoop c_r ≠ it₁ := fun hEq => by subst it₁; rw [h1, Option.some.injEq] at h2; omega
    have hItemCr : ∀ g ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt g.id) →
        scopeItemOf ctx.spec.loops a (ctx.ap.resolved.computeAt g.id) g.id = some (.childLoop c_r) := fun g hg hAncRG => by
      have hCompLt := (hv.func_scopes_valid g hg).2.1; obtain ⟨hcr0, _, hcrP, hAncCrR⟩ := LoopNest.directChildOf_spec hv.tree_wf hr hcr
      have hNeA : ctx.ap.resolved.computeAt g.id ≠ a := fun hEq =>
        hne (Nat.le_antisymm (LoopNest.Ancestor_le hv.tree_wf hr hAr) (LoopNest.Ancestor_le hv.tree_wf ha (hEq ▸ hAncRG)))
      obtain ⟨c', hc', hc'0, _, hc'P, hc'A⟩ := LoopNest.directChildOf_exists hv.tree_wf hCompLt hNeA.symm (.trans hAr hAncRG)
      simp [scopeItemOf, beq_false_of_ne hNeA, LoopNest.directChildOf_unique hv.tree_wf hCompLt hc'0 hc'P hc'A hcr0 hcrP (.trans hAncCrR hAncRG) ▸ hc']
    refine hbM.2 ▸ hPres.unfoldedOrOutside b info (hbM.2 ▸ hfb) (hbM.2.symm ▸ hLv) ?_ x (hbM.2.symm ▸ hD x hx)
    rw [hLiveRoot o.buffer info hLv]
    cases hFold : hasAnyFold ctx.fp (ctx.al.forest.findRoot o.buffer) with
    | false => exact .inl rfl
    | true =>
      refine .inr fun prodR hProdR hAncRR => ?_
      cases hPO : ctx.al.forest.parentOf? o.buffer with
      | none =>
        rw [findRoot_of_parentOf?_none hPO, hProdF₁, Option.some.injEq] at hProdR; subst prodR
        exact hItNe (Option.some.inj ((hItemCr f₁ hf₁ hAncRR).symm.trans hit₁))
      | some _ =>
        obtain ⟨_, _, prod1, _, hPr1, inp1, hinp1, hInp1Buf⟩ := folded_aliased_child_props hPO hFold
        rw [hProdF₁, Option.some.injEq] at hPr1; subst prod1
        have hProdRMem := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdR).1
        obtain ⟨iPR, i1', hIPR, hI1', _⟩ := hv.scopeItems_dep a ha prodR hProdRMem f₁ hf₁
          ⟨inp1, hinp1, hInp1Buf ▸ hProdR⟩ (.trans hAr hAncRR) hAf₁ (.childLoop c_r) it₁ (hItemCr prodR hProdRMem hAncRR) hit₁ hItNe
        rw [h1, Option.some.injEq] at hI1'; rw [h2, Option.some.injEq] at hIPR; omega

/-- `Heap.freeIfAlive` preserves `allocs.length` and every allocation `id' ≠ id`. -/
theorem Heap.freeIfAlive_props (h : Heap) (id : AllocId) :
    (h.freeIfAlive id).allocs.length = h.allocs.length ∧
    ∀ id', id' ≠ id → (h.freeIfAlive id).get? id' = h.get? id' := by
  unfold Heap.freeIfAlive; cases hg : h.allocs[id.id]? with
  | none => exact ⟨rfl, fun _ _ => rfl⟩
  | some a =>
    dsimp only; split
    · exact ⟨by simp, fun id' hne => by simp [Heap.get?, List.getElem?_set_ne (fun h => hne ((allocId_eq_iff ..).mpr h.symm))]⟩
    · exact ⟨rfl, fun _ _ => rfl⟩

/-- `BufferVal.clone` is the identity on `BufferVal`. -/
theorem BufferVal.clone_eq (b : BufferVal) : b.clone = b := rfl

/-- Every variable in `OkVarAtFoldScope ctx.fp r` has `id < ctx.fp.nextVarId`. -/
theorem okVarAtFoldScope_lt_fp_nextVarId {ctx : SimCtx} {r : LoopRef} {v : Var}
    (hvOk : OkVarAtFoldScope ctx.fp r v) : v.id < ctx.fp.nextVarId := by
  have : ctx.fp.base.sanitizer.nextVarId ≤ ctx.fp.base.nextVarId := ctx.ha.san_next_le
  have : ctx.fp.base.nextVarId ≤ ctx.fp.nextVarId := ctx.hf.nextVarId_ge
  rcases hvOk with hBase | ⟨_, sfi, _, _, _, hFind, hOmv, rfl⟩
  · have := hBase.1; omega
  · exact (ctx.hf.origMinVars_range sfi (List.mem_of_find?_eq_some hFind) v hOmv).2

/-- Variables touched by `emitBufferDecl al n` are fresh w.r.t. scope/hoisted/origMinVar/clone/other bindings. -/
theorem emitBufferDecl_vars_fresh {ctx : SimCtx} {r : LoopRef} {n : BufferNode}
    (hr : r < ctx.spec.loops.size)
    (hn : n ∈ ctx.ap.nodes) :
    (∀ v, OkVarAtFoldScope ctx.fp r v → v ≠ n.sym) ∧
    (∀ u, n.uncroppedSym = some u → ∀ v, OkVarAtFoldScope ctx.fp r v → v ≠ u) ∧
    (∀ a, 1 ≤ a → a < ctx.spec.loops.size → ctx.ap.resolved.loopVar a ≠ n.sym) ∧
    (∀ u, n.uncroppedSym = some u → ∀ a, 1 ≤ a → a < ctx.spec.loops.size → ctx.ap.resolved.loopVar a ≠ u) ∧
    (∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ n.sym) ∧
    (∀ u, n.uncroppedSym = some u → ∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ u) ∧
    (∀ b ∈ ctx.spec.buffers, b.sym ≠ n.sym → ∀ u, n.uncroppedSym = some u → b.sym ≠ u) ∧
    (∀ u, n.uncroppedSym = some u → u ≠ n.sym) ∧
    (∀ sfi ∈ ctx.fp.scopeFolds, ∀ mv, sfi.origMinVar? = some mv →
      mv ≠ n.sym ∧ ∀ u, n.uncroppedSym = some u → mv ≠ u) ∧
    (∀ k : Nat, (⟨ctx.al.nextVarId + 3 + k⟩ : Var) ≠ n.sym ∧
      ∀ u, n.uncroppedSym = some u → (⟨ctx.al.nextVarId + 3 + k⟩ : Var) ≠ u) ∧
    (∀ v' sh', ctx.al.forest.sharedSym? v' = some sh' →
      sh' ≠ n.sym ∧ ∀ u, n.uncroppedSym = some u → sh' ≠ u) ∧
    (∀ sh, ctx.al.forest.sharedSym? n.sym = some sh →
      (∀ v, OkVarAtFoldScope ctx.fp r v → v ≠ sh) ∧
      (∀ a, 1 ≤ a → a < ctx.spec.loops.size → ctx.ap.resolved.loopVar a ≠ sh) ∧
      (∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ sh) ∧
      (∀ b ∈ ctx.spec.buffers, b.sym ≠ sh) ∧
      (∀ n' ∈ ctx.ap.nodes, ∀ u', n'.uncroppedSym = some u' → u' ≠ sh) ∧
      (∀ sfi ∈ ctx.fp.scopeFolds, ∀ mv, sfi.origMinVar? = some mv → mv ≠ sh) ∧
      (∀ k : Nat, (⟨ctx.al.nextVarId + 3 + k⟩ : Var) ≠ sh) ∧
      (∀ v', v' ≠ n.sym → ∀ sh', ctx.al.forest.sharedSym? v' = some sh' → sh' ≠ sh)) ∧
    (∀ tmp, ctx.al.forest.viewTmpSym? n.sym = some tmp →
      (∀ v, OkVarAtFoldScope ctx.fp r v → v ≠ tmp) ∧
      (∀ a, 1 ≤ a → a < ctx.spec.loops.size → ctx.ap.resolved.loopVar a ≠ tmp) ∧
      (∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ tmp) ∧
      (∀ b ∈ ctx.spec.buffers, b.sym ≠ tmp) ∧
      (∀ n' ∈ ctx.ap.nodes, ∀ u', n'.uncroppedSym = some u' → u' ≠ tmp) ∧
      (∀ sfi ∈ ctx.fp.scopeFolds, ∀ mv, sfi.origMinVar? = some mv → mv ≠ tmp) ∧
      (∀ k : Nat, (⟨ctx.al.nextVarId + 3 + k⟩ : Var) ≠ tmp) ∧
      (∀ v' sh', ctx.al.forest.sharedSym? v' = some sh' → sh' ≠ tmp)) := by
  have hv := ctx.ha.resolved_valid; obtain ⟨hbMem, hbSym, _⟩ := mem_nodes_spec_buf ctx.ha hn
  have hSymLt : n.sym.id < ctx.ap.resolved.baseVarId ∧ n.sym.id < ctx.ap.resolved.nextVarId := hbSym ▸ mem_buffers_sym_lt_nextVarId hv hbMem
  have : ctx.ap.sanitizer.initVarId = ctx.ap.resolved.nextVarId := ctx.ha.san_init
  have : ctx.ap.sanitizer.initVarId ≤ ctx.ap.sanitizer.nextVarId := ctx.ha.san_wf.init_le
  have : ctx.ap.sanitizer.nextVarId ≤ ctx.ap.nextVarId := ctx.ha.san_next_le
  have : ctx.ap.nextVarId ≤ ctx.fp.nextVarId := ctx.hf.nextVarId_ge; have : ctx.fp.nextVarId ≤ ctx.al.nextVarId := ctx.hal.nextVarId_ge
  have hFindPair : ∀ {l : List (Var × Var)} {v' w : Var}, (l.find? (fun p => p.1 == v')).map Prod.snd = some w → (v', w) ∈ l := fun {l v' w} h => by
    obtain ⟨⟨k, s⟩, hF, rfl⟩ := Option.map_eq_some_iff.mp h
    exact (beq_iff_eq.mp (List.find?_some (p := fun p : Var × Var => p.1 == v') hF)) ▸ List.mem_of_find?_eq_some hF
  have hShMem : ∀ v' sh', ctx.al.forest.sharedSym? v' = some sh' → (v', sh') ∈ ctx.al.forest.sharedSyms ∧ ctx.fp.nextVarId ≤ sh'.id ∧ sh'.id < ctx.al.nextVarId :=
    fun v' sh' hSh => let hm := hFindPair hSh; ⟨hm, ctx.hal.fresh_syms_range sh' (List.mem_append_left _ (List.mem_map.mpr ⟨_, hm, rfl⟩))⟩
  have hTmpMem : ∀ v' tmp, ctx.al.forest.viewTmpSym? v' = some tmp → (v', tmp) ∈ ctx.al.forest.viewTmpSyms ∧ ctx.fp.nextVarId ≤ tmp.id ∧ tmp.id < ctx.al.nextVarId :=
    fun v' tmp hT => let hm := hFindPair hT; ⟨hm, ctx.hal.fresh_syms_range tmp (List.mem_append_right _ (List.mem_map.mpr ⟨_, hm, rfl⟩))⟩
  have hGeAp : ∀ w : Var, ctx.ap.nextVarId ≤ w.id → w ≠ n.sym ∧ ∀ u, n.uncroppedSym = some u → w ≠ u := fun w _ =>
    ⟨by var_omega, fun u hu => by have := (ctx.ha.uncropped_disjoint_hoisted n hn u hu).2.1; var_omega⟩
  have hFreshRangeDisj : ∀ w : Var, ctx.fp.nextVarId ≤ w.id → w.id < ctx.al.nextVarId →
      (∀ v, OkVarAtFoldScope ctx.fp r v → v ≠ w) ∧ (∀ a, 1 ≤ a → a < ctx.spec.loops.size → ctx.ap.resolved.loopVar a ≠ w) ∧
      (∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ w) ∧ (∀ b ∈ ctx.spec.buffers, b.sym ≠ w) ∧
      (∀ n' ∈ ctx.ap.nodes, ∀ u', n'.uncroppedSym = some u' → u' ≠ w) ∧
      (∀ sfi ∈ ctx.fp.scopeFolds, ∀ mv, sfi.origMinVar? = some mv → mv ≠ w) ∧ (∀ k : Nat, (⟨ctx.al.nextVarId + 3 + k⟩ : Var) ≠ w) := fun w _ _ =>
    ⟨fun _ hvOk => by have := okVarAtFoldScope_lt_fp_nextVarId hvOk; var_omega,
     fun a ha1 haLt => by have := resolved_loopVars_fresh hv ha1 haLt; var_omega,
     fun p hp => by have := (ctx.ha.hoisted_ids_range p hp).2.1; var_omega, fun b hb => by have := (mem_buffers_sym_lt_nextVarId hv hb).2; var_omega,
     fun n' hn' u' hu' => by have := (ctx.ha.uncropped_disjoint_hoisted n' hn' u' hu').2.1; var_omega,
     fun sfi hsfi mv hmv => by have := (ctx.hf.origMinVars_range sfi hsfi mv hmv).2; var_omega, fun _ => by var_omega⟩
  refine
    ⟨fun _ hvOk => hbSym ▸ buf_ne_of_okVarAtFoldScope ctx.hf hr hbMem hvOk, fun u hu _ hvOk => uncropped_ne_of_okVarAtFoldScope ctx.hf hr hn hu hvOk,
     fun a ha1 haLt => by have := resolved_loopVars_fresh hv ha1 haLt; var_omega,
     fun u hu a ha1 haLt => by have := resolved_loopVars_fresh hv ha1 haLt; have := (ctx.ha.uncropped_disjoint_hoisted n hn u hu).1; var_omega,
     fun p hp => by have := (ctx.ha.hoisted_ids_range p hp).1; var_omega, fun u hu p hp => (ctx.ha.uncropped_disjoint_hoisted n hn u hu).2.2 p hp,
     fun b hb _ u hu => by have := (mem_buffers_sym_lt_nextVarId hv hb).2; have := (ctx.ha.uncropped_disjoint_hoisted n hn u hu).1; var_omega,
     fun u hu => by have := (ctx.ha.uncropped_disjoint_hoisted n hn u hu).1; var_omega,
     fun sfi hsfi mv hmv => hGeAp mv (ctx.hf.origMinVars_range sfi hsfi mv hmv).1, fun _ => hGeAp _ (by dsimp only; omega),
     fun v' sh' hSh' => hGeAp sh' (by have := (hShMem v' sh' hSh').2.1; omega),
     fun sh hSh => let ⟨hmSh, hGe, hLt⟩ := hShMem n.sym sh hSh; let ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hFreshRangeDisj sh hGe hLt
       ⟨h1, h2, h3, h4, h5, h6, h7, fun v' hvNe sh' hSh' hEq => by
         subst hEq; obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem (hShMem v' sh' hSh').1; obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hmSh
         have hij := nodup_getElem?_inj (List.nodup_append.mp ctx.hal.fresh_syms_nodup).1 (i := i) (j := j) (x := sh')
           (by simp [List.getElem?_eq_getElem hi, hgi]) (by simp [List.getElem?_eq_getElem hj, hgj])
         subst hij; exact hvNe (congrArg Prod.fst (hgi.symm.trans hgj))⟩,
     fun tmp hTmp => let ⟨hmTmp, hGe, hLt⟩ := hTmpMem n.sym tmp hTmp; let ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hFreshRangeDisj tmp hGe hLt
       ⟨h1, h2, h3, h4, h5, h6, h7, fun v' sh' hSh' => (List.nodup_append.mp ctx.hal.fresh_syms_nodup).2.2 sh'
         (List.mem_map.mpr ⟨_, (hShMem v' sh' hSh').1, rfl⟩) tmp (List.mem_map.mpr ⟨_, hmTmp, rfl⟩)⟩⟩

section BufferDeclHelpers
variable {ctx : SimCtx} {r : LoopRef} {env env1 : Env} {live : LiveMap} {done done1 done' : DonePred} {st st1 : RuntimeState}

private theorem Heap.readBuf_eq_of_get?_eq {h₁ h₂ : Heap} {b : BufferVal}
    (hGet : ∀ id, b.backing = .alloc id → h₁.get? id = h₂.get? id) (c : Coord) : h₁.readBuf b c = h₂.readBuf b c := by
  unfold Heap.readBuf; split
  · rfl
  · cases hbk : b.backing with | none | const _ => rfl | alloc id => dsimp only; rw [hGet id hbk]

private theorem HeapFrame.of_get?_eq_lt {outBufs : List BufferVal} {h₀ h₁ h₂ : Heap} {bound : Nat}
    (hLen : h₀.allocs.length ≤ bound) (hFrame : HeapFrame outBufs h₀ h₁)
    (hGet : ∀ id' : AllocId, id'.id < bound → h₂.get? id' = h₁.get? id') : HeapFrame outBufs h₀ h₂ :=
  ⟨fun id0 a0 hNO hg0 => (hGet id0 (Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg0).1 hLen)).trans (hFrame.1 id0 a0 hNO hg0),
   fun ob id0 a0 hob hbk hg0 => let ⟨a1, hg1, rest⟩ := hFrame.2 ob id0 a0 hob hbk hg0
     ⟨a1, (hGet id0 (Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg0).1 hLen)).trans hg1, rest⟩⟩

private theorem SimInv.alloc_lt_of_isLive₀ (hInv : SimInv ctx r env live done st) {id : AllocId}
    (hL0 : ctx.st₀.heap.isLive id = true) : id.id < st.heap.allocs.length := by
  cases hg0 : ctx.st₀.heap.get? id with
  | none => simp [Heap.isLive, hg0] at hL0
  | some _ => exact Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg0).1 hInv.hHeapLen

private theorem SimInv.liveRootBacking_alloc_lt (hInv : SimInv ctx r env live done st)
    {b : BufferExpr} {info : LiveBufInfo} (hfb : ctx.spec.findBuffer? b.sym = some b) (hLv : live b.sym = some info)
    {id' : AllocId} (hbk' : info.rootBacking = .alloc id') : id'.id < st.heap.allocs.length := by
  cases (hInv.hLiveProps b info hfb hLv).hRoot with
  | internal _ _ _ hIR => cases BufBacking.alloc.inj (hIR.rootBacking_eq.symm.trans hbk'); exact hIR.id_lt
  | extOut _ ob0 hOR => exact hInv.alloc_lt_of_isLive₀ (ctx.outBuf_isLive₀ ob0 (List.mem_of_getElem? hOR.outBuf_at) id' (hOR.rootBacking_eq.symm.trans hbk'))
  | extIn _ ib hInR => exact hInv.alloc_lt_of_isLive₀ (ctx.inBuf_isLive₀ ib (List.mem_of_getElem? hInR.inBuf_at) id' (hInR.rootBacking_eq.symm.trans hbk'))
  | constBuf _ _ hCR => exact nomatch hCR.rootBacking_eq.symm.trans hbk'

private theorem liveBuf_root_and_parent_ne (hInv : SimInv ctx r env live done st)
    {n : BufferNode} (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym) (hLiveNone : live n.sym = none)
    {b : BufferExpr} {info : LiveBufInfo} (hfb : ctx.spec.findBuffer? b.sym = some b) (hLv : live b.sym = some info) :
    b.sym ≠ n.sym ∧ info.rootSym ≠ n.sym ∧ ∀ p tr, ctx.al.forest.parentOf? b.sym = some (p, tr) → p ≠ n.sym := by
  have hLP := hInv.hLiveProps b info hfb hLv
  have hRN : info.rootSym ≠ n.sym := fun h => by
    cases hLP.hRoot with
    | internal _ _ _ hIR => have := hIR.live_root; simp [h, hLiveNone] at this
    | extOut _ _ hOR => exact hInt.notOutput (hbSym.symm ▸ h ▸ List.mem_of_getElem? hOR.output_at)
    | extIn _ _ hInR => exact hInt.notInput (hbSym.symm ▸ h ▸ List.mem_of_getElem? hInR.input_at)
    | constBuf _ _ hCR =>
      cases Option.some.inj ((h ▸ hCR.findBuffer).symm.trans ((findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mpr ⟨hInt.mem, hbSym⟩))
      have := hInt.notConst; simp [hCR.constant_eq] at this
  refine ⟨fun h => by simp [h, hLiveNone] at hLv, hRN, fun p tr hPar => ?_⟩
  obtain ⟨_, _, _, _, _, _, hEq⟩ := (hLP.hEdgeMap p tr hPar).unpack
  exact hEq.elim (fun ⟨_, hLvP, _⟩ h => by simp [h, hLiveNone] at hLvP) (fun ⟨_, hPEqR, _⟩ => hPEqR ▸ hRN)

private theorem SimInv.restoreEnvDone (hInv0 : SimInv ctx r env live done st) (hInv1 : SimInv ctx r env1 live done1 st1)
    {n : BufferNode} (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym) (hLiveNone : live n.sym = none)
    (hDoneBack : ∀ v, v ≠ n.sym → ∀ c, done' v c → done1 v c) : SimInv ctx r env live done' st1 :=
  have hNe : ∀ v, (v ∈ ctx.spec.outputs ∨ (live v).isSome = true) → v ≠ n.sym := fun v hv hEq =>
    hv.elim (fun hOut => hInt.notOutput (hbSym.symm ▸ hEq ▸ hOut)) (fun hLv => by simp [hEq, hLiveNone] at hLv)
  { hInv0 with
    hHeapLen := hInv1.hHeapLen, hFrame := hInv1.hFrame
    hExtOut := fun j v ob0 hj hob0 => let ⟨curOb, hEO0⟩ := hInv0.hExtOut j v ob0 hj hob0; let ⟨_, hEO1⟩ := hInv1.hExtOut j v ob0 hj hob0
      ⟨curOb, { hEO0 with done_ok := fun mb hmb c hc hd' => hEO1.done_ok mb hmb c hc (hDoneBack v (hNe v (.inl (List.mem_of_getElem? hj))) c hd') }⟩
    hLiveProps := fun b info0 hfb hLv0 => let hLP0 := hInv0.hLiveProps b info0 hfb hLv0; let hLP1 := hInv1.hLiveProps b info0 hfb hLv0
      { hLP0 with
        hRoot := match hLP0.hRoot, hLP1.hRoot with
          | .internal rb rInfo id0 hIR0, .internal _ _ _ hIR1 => by
            cases Option.some.inj (hIR0.live_root.symm.trans hIR1.live_root); cases BufBacking.alloc.inj (hIR0.rootBacking_eq.symm.trans hIR1.rootBacking_eq)
            exact .internal rb rInfo id0 { hIR0 with id_lt := hIR1.id_lt, alloc_alive := hIR1.alloc_alive }
          | .internal _ _ _ hIR0, .extOut _ ob0 hOR1 =>
            absurd (hOR1.rootBacking_eq.symm.trans hIR0.rootBacking_eq) ((SimInv.internal_root_disj_ext hIR0.id_ge).2 ob0 (List.mem_of_getElem? hOR1.outBuf_at))
          | .internal _ _ _ hIR0, .extIn _ ib hInR1 =>
            absurd (hInR1.rootBacking_eq.symm.trans hIR0.rootBacking_eq) ((SimInv.internal_root_disj_ext hIR0.id_ge).1 ib (List.mem_of_getElem? hInR1.inBuf_at))
          | .internal _ _ _ hIR0, .constBuf _ _ hCR1 => nomatch hIR0.rootBacking_eq.symm.trans hCR1.rootBacking_eq
          | .extOut j ob0 hOR0, _ => .extOut j ob0 hOR0 | .extIn i ib hInR0, _ => .extIn i ib hInR0 | .constBuf rb cb hCR0, _ => .constBuf rb cb hCR0
        hTreeVal := hLP1.hTreeVal
        hValDone := fun mb hmb => let hVD := hLP1.hValDone mb hmb
          { hVD with done_cell := fun c hc hd' => hVD.done_cell c hc (hDoneBack b.sym (hNe b.sym (.inr (by simp [hLv0]))) c hd') } } }

private theorem uncroppedSym_ne_of_node_ne {n n' : BufferNode} {u' : Var}
    (hn : n ∈ ctx.ap.nodes) (hn' : n' ∈ ctx.ap.nodes) (hne : n'.sym ≠ n.sym) (hu' : n'.uncroppedSym = some u') :
    u' ≠ n.sym ∧ ∀ u, n.uncroppedSym = some u → u' ≠ u := by
  obtain ⟨hbMem, hbSym, _⟩ := mem_nodes_spec_buf ctx.ha hn; have := (ctx.ha.uncropped_disjoint_hoisted n' hn' u' hu').1
  refine ⟨by have h2 := (mem_buffers_sym_lt_nextVarId ctx.ha.resolved_valid hbMem).2; have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le; rw [hbSym] at h2; var_omega,
    fun u hu hEq => hne (congrArg BufferNode.sym ?_)⟩
  have hInj : ∀ {l : List BufferNode}, (l.filterMap (·.uncroppedSym)).Nodup →
      ∀ {a b : BufferNode}, a ∈ l → b ∈ l → a.uncroppedSym = some u → b.uncroppedSym = some u → a = b := by
    intro l; induction l with | nil => intro _ _ _ h; cases h | cons x tl ih =>
    intro hnd a b ha hb hua hub
    cases hx : x.uncroppedSym <;> simp only [List.filterMap_cons, hx, List.nodup_cons] at hnd <;>
      (rcases List.mem_cons.mp ha with rfl | ha' <;> rcases List.mem_cons.mp hb with rfl | hb')
    all_goals first | rfl | (simp [hx] at hua) | (simp [hx] at hub) | exact ih hnd ha' hb' hua hub | exact ih hnd.2 ha' hb' hua hub
    · exact absurd (List.mem_filterMap.mpr ⟨b, hb', hub⟩) (hua ▸ hnd.1)
    · exact absurd (List.mem_filterMap.mpr ⟨a, ha', hua⟩) (hub ▸ hnd.1)
  exact hInj ctx.ha.uncropped_ids_nodup hn' hn (hEq ▸ hu') hu

private theorem SimInv.dropOwned (hInv0 : SimInv ctx r env live done st)
    {n : BufferNode} (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym) (hLiveNone : live n.sym = none)
    {info : LiveBufInfo} {done_out : DonePred} {st_out st_exit : RuntimeState}
    (hInvOut : SimInv ctx r env1 (fun v => if v == n.sym then some info else live v) done_out st_out)
    (hLenExit : st_out.heap.allocs.length ≤ st_exit.heap.allocs.length)
    (hGetLt : ∀ id' : AllocId, id'.id < st.heap.allocs.length → st_exit.heap.get? id' = st_out.heap.get? id') :
    SimInv ctx r env live (fun v c => if v = n.sym then done v c else done_out v c) st_exit := by
  set live1 : LiveMap := fun v => if v == n.sym then some info else live v
  have hDropEq : (fun v => if v == n.sym then none else live1 v) = live := funext fun v => by by_cases h : v = n.sym <;> simp [live1, h, hLiveNone]
  have hDrop := hInvOut.dropLive (vDrop := n.sym) (Nat.le_trans hInvOut.hHeapLen hLenExit)
    (HeapFrame.of_get?_eq_lt hInv0.hHeapLen hInvOut.hFrame hGetLt)
    (fun _ _ ob0 _ hob0 c _ => Heap.readBuf_eq_of_get?_eq (fun id' hbk => hGetLt id' (hInv0.alloc_lt_of_isLive₀ (ctx.outBuf_isLive₀ ob0 (List.mem_of_getElem? hob0) id' hbk))) c)
    (fun b info0 hfb hLv1 hNe => by
      have hLv0 : live b.sym = some info0 := by simpa [live1, hNe] using hLv1
      obtain ⟨_, hRN, hParNe⟩ := liveBuf_root_and_parent_ne hInv0 hInt hbSym hLiveNone hfb hLv0; have hLP := hInvOut.hLiveProps b info0 hfb hLv1
      exact (hLP.withLiveExt (by simp [beq_false_of_ne hRN]) (fun p tr hP => by simp [beq_false_of_ne (hParNe p tr hP)])).withHeapUnchanged
        hLenExit (fun id0 a hBk _ hg => ⟨a, (hGetLt id0 (hInv0.liveRootBacking_alloc_lt hfb hLv0 hBk)).trans hg, rfl, rfl, rfl, rfl⟩)
        (fun c => Heap.readBuf_eq_of_get?_eq (fun id' hbk => hLP.hFullBacking.elim
          (fun hFB => hGetLt id' (hInv0.liveRootBacking_alloc_lt hfb hLv0 (hFB.symm.trans hbk))) (fun hFN => by rw [hFN] at hbk; cases hbk)) c) (fun _ _ h => h))
  rw [hDropEq] at hDrop; exact SimInv.restoreEnvDone hInv0 hDrop hInt hbSym hLiveNone fun _ hNe _ hd => by simpa [hNe] using hd
end BufferDeclHelpers

section AfterRootAlloc
private abbrev mkShBuf (id : AllocId) (elemSize : Int) (rawDims : List DimVal) : BufferVal :=
  { backing := .alloc id, elemSize := elemSize, dims := rawDims, coordMap := CoordMap.identity rawDims.length }
private abbrev mkFullBuf (ctx : SimCtx) (n : BufferNode) (shBuf : BufferVal) (eOrigBox : List (Option Int × Option Int)) : BufferVal :=
  match ctx.al.forest.sharedSym? n.sym with | some _ => shBuf.cropBuffer eOrigBox | none => shBuf
private abbrev mkRootInfo (n : BufferNode) (id : AllocId) (rawDims : List DimVal) (elemSize : Int) (shBuf fullBuf : BufferVal) : LiveBufInfo :=
  { rootSym := n.sym, rootBacking := .alloc id, allocDims := rawDims, elemSize := elemSize,
    storage := n.expr.storage, rootBuf := shBuf, sharedBuf := shBuf, fullBuf := fullBuf, curBuf := fullBuf,
    toRoot := canonCoord n.expr.dims.length, diagOffs? := some (List.replicate n.expr.dims.length 0) }

private structure RootAllocBufProps (ctx : SimCtx) (n : BufferNode) (id : AllocId)
    (ePhysBox eOrigBox : List (Option Int × Option Int)) (shBuf fullBuf : BufferVal) : Prop where
  shNb : NonBroadcast shBuf
  shDimBnd : DimBoundedByBox shBuf ePhysBox
  fullRk : fullBuf.rank = n.expr.dims.length
  fullNb : NonBroadcast fullBuf
  fullCMId : fullBuf.coordMap = CoordMap.identity n.expr.dims.length
  fullCM : CoordMapInRange fullBuf
  fullBack : fullBuf.backing = .alloc id ∨ fullBuf.backing = .none
  fullDom : ∀ c : Coord, fullBuf.ContainsCoord c ↔ MathBuf.CoordInOptBox eOrigBox c
  fullToSh : ∀ c : Coord, fullBuf.ContainsCoord c →
    fullBuf.backing = .alloc id ∧ shBuf.ContainsCoord c ∧ fullBuf.toAllocCoord c = shBuf.toAllocCoord c
  fullDimBnd : DimBoundedByBox fullBuf eOrigBox
  fullDimProps : ∀ d dv, fullBuf.dims[d]? = some dv →
    dv.stride = 1 ∧ dv.foldFactor = ((ctx.fp.dimFoldAt n.sym d).map (·.factor)).getD DimVal.unfolded

variable {ctx : SimCtx} {r : LoopRef} {env env1 : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState} {hAlloc : Heap}
  {n : BufferNode} {id : AllocId} {elemSize : Int} {rawDims : List DimVal}
  {physBox origBox : BoxExpr} {ePhysBox eOrigBox : List (Option Int × Option Int)}
  (hInv : SimInv ctx r env live done st) (hn : n ∈ ctx.ap.nodes) (hInt : IsInternalBuf ctx.spec n.expr)
  (hStEq : ctx.ap.resolved.storeAt n.sym = r) (hUnal : ctx.al.forest.parentOf? n.sym = none)
  (hAllD : ∀ (d : Nat) (dv : DimVal), rawDims[d]? = some dv →
    dv.stride = 1 ∧ dv.foldFactor = ((ctx.fp.dimFoldAt n.sym d).map (·.factor)).getD DimVal.unfolded)
  (hOrigBox : ctx.fp.rawBoundsAt r n.sym = some origBox) (hEvOrig : evalPureBox ctx.opEnv.exprFns env origBox = .ok eOrigBox)
  (hPhysUngrown : n.sym ∉ ctx.al.forest.wasGrown → physBox = origBox ∧ ePhysBox = eOrigBox)
  (hOrigSubPhys : ∀ c : Coord, MathBuf.CoordInOptBox eOrigBox c → MathBuf.CoordInOptBox ePhysBox c)
  (hLenRaw : rawDims.length = n.expr.dims.length) (hEOrigLen : eOrigBox.length = n.expr.dims.length)
  (hDimEq : ∀ (d : Nat) (dv : DimVal) (oi : Option Int × Option Int), rawDims[d]? = some dv → ePhysBox[d]? = some oi → oi = (some dv.min, some dv.max))
  (hContIff : ∀ c : Coord, (∀ (i : Nat) (d : DimVal), rawDims[i]? = some d → d.Contains (c.getD i 0)) ↔ MathBuf.CoordInOptBox ePhysBox c)

include hAllD hPhysUngrown hOrigSubPhys hLenRaw hEOrigLen hDimEq hContIff in
private theorem afterRootAlloc_fullBuf_props :
    RootAllocBufProps ctx n id ePhysBox eOrigBox (mkShBuf id elemSize rawDims) (mkFullBuf ctx n (mkShBuf id elemSize rawDims) eOrigBox) := by
  set shBuf := mkShBuf id elemSize rawDims; set fullBuf := mkFullBuf ctx n shBuf eOrigBox
  have hShNb : NonBroadcast shBuf := fun dv hdv => by
    obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hdv; have := (hAllD d dv (by rw [List.getElem?_eq_getElem hd, hgd])).1; omega
  have hShCM : CoordMapInRange shBuf := coordMapInRange_identity rawDims (.alloc id) elemSize
  have hShDimBnd : DimBoundedByBox shBuf ePhysBox := fun d dv lo? hi? hdv hoi => by
    rcases Prod.mk.inj (hDimEq d dv (lo?, hi?) hdv hoi) with ⟨rfl, rfl⟩
    exact ⟨fun _ hlo => by cases Option.some.inj hlo; exact le_refl _, fun _ hhi => by cases Option.some.inj hhi; exact le_refl _⟩
  cases hSh : ctx.al.forest.sharedSym? n.sym with
  | none =>
    have hNG : n.sym ∉ ctx.al.forest.wasGrown := fun hG => by have := (ctx.hal.sharedSyms_complete n.sym).mp hG; simp [hSh] at this
    have hEPEq := (hPhysUngrown hNG).2; have hEq : fullBuf = shBuf := by simp [fullBuf, mkFullBuf, hSh]
    exact ⟨hShNb, hShDimBnd, hEq ▸ hLenRaw, hEq ▸ hShNb, by simp [hEq, shBuf, hLenRaw], hEq ▸ hShCM,
      .inl (by simp [hEq, shBuf]), fun c => by rw [hEq, ← hEPEq]; exact hContIff c,
      fun c hc => ⟨by simp [hEq, shBuf], hEq ▸ hc, by simp [hEq]⟩, hEq ▸ hEPEq ▸ hShDimBnd, hEq ▸ hAllD⟩
  | some _ =>
    have hEq : fullBuf = shBuf.cropBuffer eOrigBox := by simp [fullBuf, mkFullBuf, hSh]
    have hStrOk : ∀ (d : Nat) (lo? hi? : Option Int), eOrigBox[d]? = some (lo?, hi?) → (lo?.isSome || hi?.isSome) = true → (shBuf.dim d).stride ≠ 0 :=
      fun d _ _ hd _ => by
        have hdLt : d < rawDims.length := by have := (List.getElem?_eq_some_iff.mp hd).1; omega
        simp [shBuf, BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdLt, (hAllD d rawDims[d] (List.getElem?_eq_getElem hdLt)).1]
    obtain ⟨hCropIff, hCropBk⟩ := cropBuffer_containsCoord_and_backing (by rw [hEOrigLen]; exact le_of_eq hLenRaw.symm) hStrOk
    refine ⟨hShNb, hShDimBnd, by rw [hEq, cropBuffer_rank]; exact hLenRaw, hEq ▸ cropBuffer_nonBroadcast hShNb eOrigBox,
      by rw [hEq, cropBuffer_coordMap]; simp [shBuf, hLenRaw],
      fun ae hae p hp => hEq ▸ (cropBuffer_rank shBuf eOrigBox).symm ▸ hShCM ae (cropBuffer_coordMap shBuf eOrigBox ▸ hEq ▸ hae) p hp,
      hEq ▸ cropBuffer_backing_cases shBuf eOrigBox,
      fun c => by rw [hEq, hCropIff c]; exact ⟨fun ⟨_, hO⟩ => hO, fun hO => ⟨(hContIff c).mpr (hOrigSubPhys c hO), hO⟩⟩,
      fun c hc => by rw [hEq] at hc ⊢; exact ⟨hCropBk c hc, ((hCropIff c).mp hc).1, by unfold BufferVal.toAllocCoord; rw [cropBuffer_coordMap]⟩,
      fun d dv lo? hi? hdv hoi => (cropBuffer_dim_props shBuf eOrigBox d).2.2.2 lo? hi? dv hoi (hEq ▸ hdv), fun d dv hdv => ?_⟩
    rw [hEq] at hdv; obtain ⟨hStrEq, hFlEq, _, _⟩ := cropBuffer_dim_props shBuf eOrigBox d
    have hdLt : d < rawDims.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; rwa [show (shBuf.cropBuffer eOrigBox).dims.length = rawDims.length from cropBuffer_rank ..] at this
    rw [hdv, List.getElem?_eq_getElem hdLt, Option.map_some, Option.map_some, Option.some.injEq] at hStrEq hFlEq
    exact ⟨hStrEq.trans (hAllD d rawDims[d] (List.getElem?_eq_getElem hdLt)).1, hFlEq.trans (hAllD d rawDims[d] (List.getElem?_eq_getElem hdLt)).2⟩

include hInv hn hStEq hOrigBox hEvOrig hPhysUngrown hLenRaw hEOrigLen hDimEq in
private theorem afterRootAlloc_curExtent_le_fold :
    ∀ (d : Nat) (dv : DimVal) (fi : DimFoldInfo),
      (mkFullBuf ctx n (mkShBuf id elemSize rawDims) eOrigBox).dims[d]? = some dv →
      ctx.fp.dimFoldAt n.expr.sym d = some fi → ctx.spec.loops.Ancestor fi.loopRef r → dv.extent ≤ fi.factor := by
  intro d dv fi hdv hDF hAncFi
  have hv := ctx.ha.resolved_valid; obtain ⟨hbMem, hbSym, _⟩ := mem_nodes_spec_buf ctx.ha hn
  obtain ⟨bf, hFindBf, _⟩ := ctx.hf.bufFolds_valid n.expr hbMem
  have hNotG : n.sym ∉ ctx.al.forest.wasGrown := fun hG => by
    obtain ⟨_, _, _, gv⟩ := ctx.hal.grown_valid n.sym hG; have hNF := gv.noFoldOrSlide
    unfold hasAnyFoldOrSlide at hNF; unfold FoldedPipeline.dimFoldAt at hDF; rw [hbSym] at hDF hFindBf
    simp only [hFindBf, Option.bind_some] at hDF; simp [hFindBf] at hNF
    cases h0 : bf.foldFactors[d]? with | none => simp [h0] at hDF | some x =>
    cases x with | none => simp [h0] at hDF | some fi' => exact nomatch hNF.1 (some fi') (List.mem_of_getElem? h0)
  have hShNone : ctx.al.forest.sharedSym? n.sym = none := by
    cases h0 : ctx.al.forest.sharedSym? n.sym with | none => rfl | some _ => exact absurd ((ctx.hal.sharedSyms_complete n.sym).mpr (by simp [h0])) hNotG
  rw [show mkFullBuf ctx n (mkShBuf id elemSize rawDims) eOrigBox = mkShBuf id elemSize rawDims by simp [mkFullBuf, hShNone]] at hdv
  obtain ⟨_, _, hFV⟩ := ctx.hf.dimFoldValid hbMem hDF
  have hFiEqR : fi.loopRef = r := Nat.le_antisymm (LoopNest.Ancestor_le hv.tree_wf hInv.hr hAncFi)
    (LoopNest.Ancestor_le hv.tree_wf hFV.loopRef_lt (hStEq ▸ hbSym ▸ hFV.storeAt_anc))
  have hdE : d < eOrigBox.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; dsimp only at this; omega
  have hGetE : eOrigBox[d]? = some (some dv.min, some dv.max) := by
    rw [List.getElem?_eq_getElem hdE]; exact congrArg some (hDimEq d dv eOrigBox[d] hdv (by rw [(hPhysUngrown hNotG).2, List.getElem?_eq_getElem hdE]))
  have hExtLe := hFV.extent_le origBox (by rw [hFiEqR, hbSym]; exact hOrigBox) ctx.opEnv.exprFns env eOrigBox (hFiEqR ▸ hInv.foldIntEnv)
    (fun sa h1 hSa => let ⟨stp, hEvS, _⟩ := (hInv.hAncLV r (hFiEqR ▸ h1) (.refl _)).2.1 sa (hFiEqR ▸ hSa); ⟨stp, hEvS⟩) hEvOrig dv.min dv.max hGetE
  have := hFV.factor_pos; unfold DimVal.extent; split <;> omega

include hInv hn hInt hStEq hUnal hAllD hOrigBox hEvOrig hPhysUngrown hOrigSubPhys hLenRaw hEOrigLen hDimEq hContIff in
private theorem afterRootAlloc_newLiveBuf (hIdEq : id.id = st.heap.allocs.length) (hAllocLenHeap : hAlloc.allocs.length = st.heap.allocs.length + 1)
    (hGetSelf : hAlloc.get? id = some (Alloc.empty rawDims elemSize n.expr.storage))
    (hEvOrig1 : evalPureBox ctx.opEnv.exprFns env1 origBox = .ok eOrigBox) (hEvPhys1 : evalPureBox ctx.opEnv.exprFns env1 physBox = .ok ePhysBox)
    (hPhysGrown : n.sym ∈ ctx.al.forest.wasGrown → ctx.al.forest.physBoundsOf? n.sym = some physBox)
    (hLkSym : env1.lookupBuf n.sym = some (mkFullBuf ctx n (mkShBuf id elemSize rawDims) eOrigBox))
    (hLkUnc : ∀ n'' u, ctx.ap.findNode? n.sym = some n'' → n''.uncroppedSym = some u → env1.lookupBuf u = some (mkFullBuf ctx n (mkShBuf id elemSize rawDims) eOrigBox))
    (hLkSh : ∀ shSym, ctx.al.forest.sharedSym? n.sym = some shSym → env1.lookupBuf shSym = some (mkShBuf id elemSize rawDims)) :
    LiveBufValid ctx r env1 (fun v => if v == n.sym then some (mkRootInfo n id rawDims elemSize (mkShBuf id elemSize rawDims) (mkFullBuf ctx n (mkShBuf id elemSize rawDims) eOrigBox)) else live v)
      (fun v c => if v = n.sym then False else done v c) { st with heap := hAlloc } n.expr
      (mkRootInfo n id rawDims elemSize (mkShBuf id elemSize rawDims) (mkFullBuf ctx n (mkShBuf id elemSize rawDims) eOrigBox)) := by
  have hv := ctx.ha.resolved_valid; obtain ⟨hbMem, hbSym, hfn⟩ := mem_nodes_spec_buf ctx.ha hn
  have hUncIsSome := (ctx.ha.nodeValid hbMem (hbSym ▸ hfn)).uncroppedSym_isSome
  have hRootSelf : ctx.al.forest.findRoot n.sym = n.sym := findRoot_of_parentOf?_none hUnal
  have hBP := afterRootAlloc_fullBuf_props (id := id) (elemSize := elemSize) hAllD hPhysUngrown hOrigSubPhys hLenRaw hEOrigLen hDimEq hContIff
  have hLkIn : env1.lookupBuf (inputSymForUse ctx.ap n.sym) = some (mkFullBuf ctx n (mkShBuf id elemSize rawDims) eOrigBox) := by
    unfold inputSymForUse; rw [hfn]; dsimp only
    cases hNeed : n.needsUncropped with | false => exact hLkSym | true =>
    cases hu : n.uncroppedSym with | none => simp [hNeed, hu] at hUncIsSome | some u => exact hLkUnc n u hfn hu
  have hCurEqRaw : ctx.fp.curBoundsAt r n.expr.sym = some origBox := by
    rw [fp_curBoundsAt_eq_rawBoundsAt_of_not_slid_anc ctx.hf hInv.hr hbMem]
    · exact hbSym.symm ▸ hOrigBox
    · intro si hSl hAncSi
      have hSlV := ctx.hf.slideInfoValid hbMem hSl; have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hSlV.loopRef_pos) hSlV.loopRef_lt
      exact Nat.not_le.mpr hParLt (Nat.le_trans (LoopNest.Ancestor_le hv.tree_wf hInv.hr hAncSi)
        (LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLt hSlV.loopRef_lt) (hStEq ▸ hbSym ▸ hSlV.storeAt_anc_parent)))
  have hNotExtRo : ¬ (n.sym ∈ ctx.spec.inputs ∨ ∃ rb, ctx.spec.findBuffer? n.sym = some rb ∧ rb.constant.isSome = true) := by
    rintro (hIn | ⟨rb, hfrb, hC⟩)
    · exact hInt.notInput (hbSym.symm ▸ hIn)
    · cases Option.some.inj (hfrb.symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, hbSym⟩))
      have := hInt.notConst; cases h0 : n.expr.constant <;> simp [h0] at hC this
  refine
    { hRootSym := by dsimp only [mkRootInfo]; rw [hbSym, hRootSelf]
      hRoot := .internal n.expr _ id
        { findBuffer := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, hbSym⟩, isInternal := hInt, live_root := by simp [mkRootInfo]
          rootBacking_eq := rfl, rInfo_rootBacking_eq := rfl, allocDims_eq := rfl, rootBuf_eq := rfl
          id_ge := hIdEq ▸ hInv.hHeapLen, id_lt := by dsimp only; rw [hIdEq, hAllocLenHeap]; omega
          alloc_alive := ⟨Alloc.empty rawDims elemSize n.expr.storage, hGetSelf, rfl, rfl, rfl, rfl⟩
          sharedBuf_backing := rfl, sharedBuf_dims := rfl, sharedBuf_rank := hLenRaw
          sharedBuf_coordMap := by dsimp only [mkRootInfo, mkShBuf]; rw [hLenRaw]
          sharedBuf_nonBroadcast := hBP.shNb, allocDims_props := hbSym.symm ▸ hAllD, self_rInfo_eq := fun _ => rfl
          self_grown := fun _ hG => by
            obtain ⟨shSym, hSh⟩ := Option.isSome_iff_exists.mp ((ctx.hal.sharedSyms_complete n.sym).mp (hbSym ▸ hG))
            exact ⟨shSym, physBox, ePhysBox, hbSym.symm ▸ hSh, hLkSh shSym hSh, hbSym.symm ▸ hPhysGrown (hbSym ▸ hG), hEvPhys1, hContIff, hBP.shDimBnd⟩
          self_notGrown := fun _ hNG => by
            have hShNone : ctx.al.forest.sharedSym? n.sym = none := by
              cases h0 : ctx.al.forest.sharedSym? n.sym with | none => rfl | some _ => exact absurd ((ctx.hal.sharedSyms_complete n.sym).mpr (by simp [h0])) (hbSym ▸ hNG)
            simp [mkFullBuf, hShNone] }
      hEnvCur := hbSym.symm ▸ hLkSym, hEnvFull := hbSym.symm ▸ hLkIn, hEnvUnc := fun n'' u hfn'' hu => hLkUnc n'' u (hbSym ▸ hfn'') hu
      hFullBacking := hBP.fullBack, hCurBacking := hBP.fullBack, hFullCM := hBP.fullCM, hCurCM := hBP.fullCM
      hFullToRoot := fun c hc => let ⟨hBk, hcSh, hMap⟩ := hBP.fullToSh c hc
        ⟨hBk, (ContainsCoord_congr _ (fun d hd => canonCoord_getD (hLenRaw ▸ hd) c)).mpr hcSh,
          hMap.trans (toAllocCoord_congr (coordMapInRange_identity rawDims (.alloc id) elemSize) (fun d hd => (canonCoord_getD (hLenRaw ▸ hd) c).symm))⟩
      hInRootOrig := fun rInfo hLvR _ c hc => by
        simp only [mkRootInfo, beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hLvR; subst rInfo
        exact (ContainsCoord_congr _ (fun d hd => canonCoord_getD (hBP.fullRk ▸ hd) c)).mpr hc
      hCurToFull := fun c hc => ⟨(hBP.fullToSh c hc).1, hc, rfl⟩
      hMutable := fun _ _ =>
        { full_rank := hBP.fullRk, cur_rank := hBP.fullRk, full_nonBroadcast := hBP.fullNb, cur_nonBroadcast := hBP.fullNb
          toRoot_len := fun c => by dsimp only [mkRootInfo]; rw [show (mkShBuf id elemSize rawDims).rank = n.expr.dims.length from hLenRaw]; exact canonCoord_length _ c
          toRoot_congr := fun c₁ c₂ h => List.ext_getElem (by simp [canonCoord]) fun d hd _ => by simpa [canonCoord, List.getElem_map, List.getElem_range] using h d (by simpa [canonCoord] using hd)
          toRoot_inj := fun c₁ c₂ h d hd => by have := congrArg (fun x => x.getD d 0) h; rwa [canonCoord_getD hd c₁, canonCoord_getD hd c₂] at this
          allocBox_ok := ⟨origBox, eOrigBox, by rw [hbSym, hStEq]; exact hOrigBox, hEvOrig1, hBP.fullDom, hBP.fullDimBnd⟩
          full_foldFactor := fun _ d dv hdv => by rw [hbSym, ctx.al.effectiveDimFoldAt_root d hUnal]; exact (hBP.fullDimProps d dv hdv).2
          cur_foldFactor := fun _ d dv hdv => by rw [hbSym, ctx.al.effectiveDimFoldAt_root d hUnal]; exact (hBP.fullDimProps d dv hdv).2
          cur_extent_le_fold := afterRootAlloc_curExtent_le_fold hInv hn hStEq hOrigBox hEvOrig hPhysUngrown hLenRaw hEOrigLen hDimEq
          extOut_nsa := fun hOut => absurd (by rw [hbSym, hRootSelf] at hOut; exact hbSym.symm ▸ hOut) hInt.notOutput
          diag_valid := fun _ _ => ⟨List.replicate n.expr.dims.length 0, rfl,
            fun _ => hBP.fullRk ▸ diagonalCoordMap_identity _ (hBP.fullRk.symm ▸ hBP.fullCMId), fun d dv hdv => (hBP.fullDimProps d dv hdv).1⟩
          self_root := fun _ => ⟨hBP.fullCMId, hBP.fullCMId, fun _ => rfl⟩ }
      hCurDom := fun _ _ _ => ⟨origBox, eOrigBox, hCurEqRaw, hEvOrig1, hBP.fullDom, hBP.fullDimBnd⟩
      hEdgeMap := fun _ _ hP => by rw [hbSym, hUnal] at hP; cases hP
      hTreeVal := fun _ _ hmb hmbR => by
        rw [hbSym] at hmb; cases Option.some.inj (hmb.symm.trans hmbR)
        exact ⟨fun _ _ _ _ _ => rfl, fun _ hExt => absurd hExt hNotExtRo, fun _ hExt => absurd hExt hNotExtRo, fun _ _ hP => by rw [hbSym, hUnal] at hP; cases hP⟩
      hValDone := fun _ _ =>
        ⟨fun _ _ _ _ c hc => .inl (by dsimp only [mkRootInfo]; unfold Heap.readBuf; rw [(containsCoord_iff _ c).mpr hc]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]; rw [(hBP.fullToSh c hc).1]; dsimp only; rw [hGetSelf]; rfl),
         fun _ _ hD => by simp [hbSym] at hD⟩ }

include hInv hn hInt in
private theorem afterRootAlloc_oldLiveBuf (hbSym : n.expr.sym = n.sym) (hLiveNone : live n.sym = none)
    {infoNew : LiveBufInfo} (hAllocLen : st.heap.allocs.length ≤ hAlloc.allocs.length)
    (hGetOld : ∀ id' : AllocId, id'.id < st.heap.allocs.length → hAlloc.get? id' = st.heap.get? id')
    (hEnvPres : ∀ v, v ≠ n.sym → (∀ u, n.uncroppedSym = some u → v ≠ u) → (∀ sh, ctx.al.forest.sharedSym? n.sym = some sh → v ≠ sh) → env1 v = env v)
    (hAgR : ∀ w, OkVarAtFoldScope ctx.fp r w → env1 w = env w)
    {b : BufferExpr} {info' : LiveBufInfo} (hfb : ctx.spec.findBuffer? b.sym = some b) (hLv : live b.sym = some info') :
    LiveBufValid ctx r env1 (fun v => if v == n.sym then some infoNew else live v) done { st with heap := hAlloc } b info' := by
  have hbM := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfb
  obtain ⟨b', hfb', hIntB, hStAnc⟩ := hInv.hLiveSound b.sym info' hLv; rw [hfb, Option.some.injEq] at hfb'; subst b'
  obtain ⟨_, _, _, _, _, _, hNotBufU, _, _, _, hNotShO, hShFresh, _⟩ := emitBufferDecl_vars_fresh hInv.hr hn
  obtain ⟨hEq, hRN, hParNe⟩ := liveBuf_root_and_parent_ne hInv hInt hbSym hLiveNone hfb hLv; have hLP := hInv.hLiveProps b info' hfb hLv
  have hEnvB : env1 b.sym = env b.sym := hEnvPres b.sym hEq (hNotBufU b hbM.1 hEq) (fun sh hsh => (hShFresh sh hsh).2.2.2.1 b hbM.1)
  have hUncEq : ∀ n'' u', ctx.ap.findNode? b.sym = some n'' → n''.uncroppedSym = some u' → env1 u' = env u' := fun n'' u' hfn'' hu' => by
    obtain ⟨hn''Mem, hn''Sym⟩ := (findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn''
    obtain ⟨hne1, hne2⟩ := uncroppedSym_ne_of_node_ne hn hn''Mem (hn''Sym.symm ▸ hEq) hu'
    exact hEnvPres u' hne1 hne2 (fun sh hsh => (hShFresh sh hsh).2.2.2.2.1 n'' hn''Mem u' hu')
  have hLkFull : env1.lookupBuf (inputSymForUse ctx.ap b.sym) = some info'.fullBuf := by
    have hOld := hLP.hEnvFull; unfold inputSymForUse at hOld ⊢
    cases hfnB : ctx.ap.findNode? b.sym with | none => simpa [hfnB, Env.lookupBuf, hEnvB] using hOld | some nB =>
    cases hNeedB : nB.needsUncropped with | false => simpa [hfnB, hNeedB, Env.lookupBuf, hEnvB] using hOld | true =>
    cases huB : nB.uncroppedSym with
    | none => simpa [hfnB, hNeedB, huB, Env.lookupBuf, hEnvB] using hOld
    | some uB => simpa [hfnB, hNeedB, huB, Env.lookupBuf, hUncEq nB uB hfnB huB] using hOld
  have hLkSh : b.sym = info'.rootSym → b.sym ∈ ctx.al.forest.wasGrown →
      ∀ shSym, ctx.al.forest.sharedSym? b.sym = some shSym → env1.lookupBuf shSym = some info'.sharedBuf := fun hSelf hG shSym hShB => by
    have hLkOld : env.lookupBuf shSym = some info'.sharedBuf := by
      cases hLP.hRoot with
      | internal _ _ _ hIR => obtain ⟨sh', _, _, hSh', hLk, _⟩ := hIR.self_grown hSelf hG; cases Option.some.inj (hShB.symm.trans hSh'); exact hLk
      | extOut _ _ hOR => exact absurd (List.mem_of_getElem? (hSelf ▸ hOR.output_at)) hIntB.notOutput
      | extIn _ _ hInR => exact absurd (List.mem_of_getElem? (hSelf ▸ hInR.input_at)) hIntB.notInput
      | constBuf _ _ hCR => cases Option.some.inj ((hSelf ▸ hfb).symm.trans hCR.findBuffer); have := hIntB.notConst; simp [hCR.constant_eq] at this
    simpa [Env.lookupBuf, hEnvPres shSym (hNotShO b.sym shSym hShB).1 (fun u hu => (hNotShO b.sym shSym hShB).2 u hu)
      (fun sh hsh => (hShFresh sh hsh).2.2.2.2.2.2.2 b.sym hEq shSym hShB)] using hLkOld
  exact ((hLP.mapEnv hInv.hr hbM.1 hStAnc hAgR (by simpa [Env.lookupBuf, hEnvB] using hLP.hEnvCur) hLkFull
    (fun n'' u' hfn'' hu' => by simpa [Env.lookupBuf, hUncEq n'' u' hfn'' hu'] using hLP.hEnvUnc n'' u' hfn'' hu') hLkSh).withLiveExt
    (live' := fun v => if v == n.sym then some infoNew else live v) (by simp [beq_false_of_ne hRN])
    (fun p tr hP => by simp [beq_false_of_ne (hParNe p tr hP)])).withHeapUnchanged hAllocLen
    (fun id0 a _ _ hg => ⟨a, (hGetOld id0 (List.getElem?_eq_some_iff.mp hg).1).trans hg, rfl, rfl, rfl, rfl⟩)
    (fun c => Heap.readBuf_eq_of_get?_eq (fun id' hbk => hLP.hFullBacking.elim
      (fun hFB => hGetOld id' (hInv.liveRootBacking_alloc_lt hfb hLv (hFB.symm.trans hbk))) (fun hFN => by rw [hFN] at hbk; cases hbk)) c) (fun _ _ h => h)
end AfterRootAlloc

/-- Extend `SimInv` with a freshly allocated unaliased internal root buffer `n` at scope `r`. -/
theorem SimInv.afterRootAlloc {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    {n : BufferNode} (hn : n ∈ ctx.ap.nodes)
    (hInt : IsInternalBuf ctx.spec n.expr)
    (hStEq : ctx.ap.resolved.storeAt n.sym = r)
    (hUnal : ctx.al.forest.parentOf? n.sym = none)
    (hLiveNone : live n.sym = none)
    {elemSize : Int} {rawDims : List DimVal}
    {physBox : BoxExpr} {ePhysBox : List (Option Int × Option Int)}
    {origBox : BoxExpr} {eOrigBox : List (Option Int × Option Int)}
    (hAllD : ∀ (d : Nat) (dv : DimVal), rawDims[d]? = some dv →
      dv.stride = 1 ∧ dv.foldFactor = ((ctx.fp.dimFoldAt n.sym d).map (·.factor)).getD DimVal.unfolded)
    (hOrigBox : ctx.fp.rawBoundsAt r n.sym = some origBox)
    (hEvOrig : evalPureBox ctx.opEnv.exprFns env origBox = .ok eOrigBox)
    (hEvPhys : evalPureBox ctx.opEnv.exprFns env physBox = .ok ePhysBox)
    (hPhysSafe : BoxSafe (OkVarAtFoldScope ctx.fp r) physBox)
    (hPhysGrown : n.sym ∈ ctx.al.forest.wasGrown → ctx.al.forest.physBoundsOf? n.sym = some physBox)
    (hPhysUngrown : n.sym ∉ ctx.al.forest.wasGrown → physBox = origBox ∧ ePhysBox = eOrigBox)
    (hOrigSubPhys : ∀ c : Coord, MathBuf.CoordInOptBox eOrigBox c → MathBuf.CoordInOptBox ePhysBox c)
    (hLenRaw : rawDims.length = n.expr.dims.length)
    (hDimEq : ∀ (d : Nat) (dv : DimVal) (oi : Option Int × Option Int),
      rawDims[d]? = some dv → ePhysBox[d]? = some oi → oi = (some dv.min, some dv.max))
    (hContIff : ∀ c : Coord,
      (∀ (i : Nat) (d : DimVal), rawDims[i]? = some d → d.Contains (c.getD i 0)) ↔
      MathBuf.CoordInOptBox ePhysBox c) :
    let (id, shBuf, hAlloc) := st.heap.alloc rawDims elemSize n.expr.storage
    let fullBuf := match ctx.al.forest.sharedSym? n.sym with
      | some _ => shBuf.cropBuffer eOrigBox
      | none => shBuf
    let envBase := match ctx.al.forest.sharedSym? n.sym with
      | some shSym => (env.set shSym (.buf shBuf)).set n.sym (.buf fullBuf)
      | none => env.set n.sym (.buf fullBuf)
    let env1 := match n.uncroppedSym with
      | some u => envBase.set u (.buf fullBuf)
      | none => envBase
    let info : LiveBufInfo :=
      { rootSym := n.sym, rootBacking := .alloc id, allocDims := rawDims, elemSize := elemSize,
        storage := n.expr.storage, rootBuf := shBuf, sharedBuf := shBuf, fullBuf := fullBuf, curBuf := fullBuf,
        toRoot := canonCoord n.expr.dims.length, diagOffs? := some (List.replicate n.expr.dims.length 0) }
    let live1 : LiveMap := fun v => if v == n.sym then some info else live v
    let done1 : DonePred := fun v c => if v = n.sym then False else done v c
    id.id = st.heap.allocs.length ∧
    hAlloc.allocs.length = st.heap.allocs.length + 1 ∧
    SimInv ctx r env1 live1 done1 { st with heap := hAlloc } ∧
    (∀ v, OkVarAtFoldScope ctx.fp r v → env1 v = env v) := by
  have hv := ctx.ha.resolved_valid; obtain ⟨hbMem, hbSym, hfn⟩ := mem_nodes_spec_buf ctx.ha hn
  obtain ⟨hNotOkS, hNotOkU, _, _, hNotHoistS, hNotHoistU, hNotBufU, hUncNeS, _, hNotExtClone, hNotShO, hShFresh, _⟩ := emitBufferDecl_vars_fresh hInv.hr hn
  dsimp only [Heap.alloc]
  let id : AllocId := ⟨st.heap.allocs.length⟩; let shBuf := mkShBuf id elemSize rawDims
  let hAlloc : Heap := ⟨st.heap.allocs ++ [Alloc.empty rawDims elemSize n.expr.storage]⟩; let fullBuf := mkFullBuf ctx n shBuf eOrigBox
  let envBase : Env := match ctx.al.forest.sharedSym? n.sym with | some shSym => (env.set shSym (.buf shBuf)).set n.sym (.buf fullBuf) | none => env.set n.sym (.buf fullBuf)
  let env1 : Env := match n.uncroppedSym with | some u => envBase.set u (.buf fullBuf) | none => envBase
  let info := mkRootInfo n id rawDims elemSize shBuf fullBuf
  let live1 : LiveMap := fun v => if v == n.sym then some info else live v; let done1 : DonePred := fun v c => if v = n.sym then False else done v c
  have hEnvPres : ∀ v, v ≠ n.sym → (∀ u, n.uncroppedSym = some u → v ≠ u) → (∀ sh, ctx.al.forest.sharedSym? n.sym = some sh → v ≠ sh) → env1 v = env v :=
    fun v hns hnu hnsh => by
      have hB : envBase v = env v := by dsimp only [envBase]; cases hsh : ctx.al.forest.sharedSym? n.sym with
        | none => exact Env.set_ne env _ hns | some sh => simp [Env.set, beq_false_of_ne hns, beq_false_of_ne (hnsh sh hsh)]
      dsimp only [env1]; cases hu : n.uncroppedSym with | none => exact hB | some u => simp [Env.set, beq_false_of_ne (hnu u hu), hB]
  have hAgR : ∀ v, OkVarAtFoldScope ctx.fp r v → env1 v = env v := fun v hvOk => hEnvPres v (hNotOkS v hvOk) (fun u hu => hNotOkU u hu v hvOk) (fun sh hsh => (hShFresh sh hsh).1 v hvOk)
  have hGetOld : ∀ id' : AllocId, id'.id < st.heap.allocs.length → hAlloc.get? id' = st.heap.get? id' := fun _ hlt => by simp [hAlloc, Heap.get?, List.getElem?_append_left hlt]
  have hAllocLenHeap : hAlloc.allocs.length = st.heap.allocs.length + 1 := by simp [hAlloc]
  obtain ⟨origBox', _, hOrigBox', _, hOrigLen, _, hOrigSafe, _, _⟩ := ctx.hf.bounds_complete r hInv.hr n.expr hbMem
  rw [hbSym, hOrigBox, Option.some.injEq] at hOrigBox'; subst origBox'
  have hEOrigLen : eOrigBox.length = n.expr.dims.length := by rw [(evalPureBox_getElem?_ok hEvOrig).1, hOrigLen]
  have hSetUnc : ∀ {v val}, envBase v = some (.buf val) → (∀ u, n.uncroppedSym = some u → v ≠ u) → env1.lookupBuf v = some val := fun hB hne => by
    dsimp only [env1, Env.lookupBuf]; cases hu : n.uncroppedSym with | none => simp [hB, RuntimeVal.asBuf?] | some u => simp [Env.set, beq_false_of_ne (hne u hu), hB, RuntimeVal.asBuf?]
  have hInvDone1 : SimInv ctx r env live done1 st := SimInv.restoreEnvDone hInv hInv hInt hbSym hLiveNone fun _ hNe _ hd1 => by simpa [done1, hNe] using hd1
  have hLive1Eq : (fun v => if v == n.expr.sym then some info else live v) = live1 := funext fun v => by simp [live1, hbSym]
  have hPush : SimInv ctx r env1 (fun v => if v == n.expr.sym then some info else live v) done1 { st with heap := hAlloc } :=
    hInvDone1.pushLive ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, rfl⟩) hInt (by rw [hbSym, hStEq]; exact .refl r)
      (by dsimp only; rw [hAllocLenHeap]; have := hInv.hHeapLen; omega) (HeapFrame.of_get?_eq_lt hInv.hHeapLen hInv.hFrame hGetOld) hAgR
      (fun p hp => hEnvPres p.1 (hNotHoistS p hp) (fun u hu => hNotHoistU u hu p hp) (fun sh hsh => (hShFresh sh hsh).2.2.1 p hp))
      (fun b hb hNe => by simp [Env.lookupBuf, hEnvPres b.sym (hbSym ▸ hNe) (hNotBufU b hb (hbSym ▸ hNe)) (fun sh hsh => (hShFresh sh hsh).2.2.2.1 b hb)])
      (fun k _ => by simp [Env.lookupBuf, hEnvPres ⟨ctx.al.nextVarId + 3 + k⟩ (hNotExtClone k).1 (hNotExtClone k).2 (fun sh hsh => (hShFresh sh hsh).2.2.2.2.2.2.1 k)])
      (fun _ _ ob0 _ hob0 c _ => Heap.readBuf_eq_of_get?_eq (fun id' hbk => hGetOld id' (hInv.alloc_lt_of_isLive₀ (ctx.outBuf_isLive₀ ob0 (List.mem_of_getElem? hob0) id' hbk))) c)
      (hLive1Eq.symm ▸ (afterRootAlloc_newLiveBuf hInv hn hInt hStEq hUnal hAllD hOrigBox hEvOrig hPhysUngrown hOrigSubPhys hLenRaw hEOrigLen hDimEq hContIff
        rfl hAllocLenHeap (by simp [hAlloc, id, Heap.get?]) ((evalPureBox_agreeOn_foldScope hOrigSafe hAgR).trans hEvOrig)
        ((evalPureBox_agreeOn_foldScope hPhysSafe hAgR).trans hEvPhys) hPhysGrown
        (hSetUnc (val := fullBuf) (by dsimp only [envBase]; cases ctx.al.forest.sharedSym? n.sym <;> simp [Env.set]) fun u hu => (hUncNeS u hu).symm)
        (fun _ _ hfn'' hu => by cases Option.some.inj (hfn.symm.trans hfn''); simp [env1, hu, Env.lookupBuf, RuntimeVal.asBuf?]; rfl)
        (fun shSym hSh => hSetUnc (val := shBuf) (by simp [envBase, hSh, Env.set, beq_false_of_ne (hNotShO n.sym shSym hSh).1]) (hNotShO n.sym shSym hSh).2) :
        LiveBufValid ctx r env1 live1 done1 { st with heap := hAlloc } n.expr info))
      (fun b info' hfb hLv _ => hLive1Eq.symm ▸ (afterRootAlloc_oldLiveBuf hInvDone1 hn hInt hbSym hLiveNone
        (by rw [hAllocLenHeap]; omega) hGetOld hEnvPres hAgR hfb hLv : LiveBufValid ctx r env1 live1 done1 { st with heap := hAlloc } b info'))
      (fun vOld infoOld hLvOld _ _ _ id0 hBkNew hBkOld => by
        obtain ⟨bOld, hfbOld, _, _⟩ := hInv.hLiveSound vOld infoOld hLvOld; have hbmOld := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbOld
        have hLtOld := hInv.liveRootBacking_alloc_lt (hbmOld.2 ▸ hfbOld) (hbmOld.2.symm ▸ hLvOld) hBkOld
        simp only [info, BufBacking.alloc.injEq] at hBkNew; rw [← hBkNew] at hLtOld; dsimp only [id] at hLtOld; omega)
  rw [hLive1Eq] at hPush; exact ⟨rfl, hAllocLenHeap, hPush, hAgR⟩

/-- Restore `SimInv` after exiting an unaliased root's `emitBufferDecl` (freeing `id`). -/
theorem SimInv.afterFree {ctx : SimCtx} {r : LoopRef} {env env1 : Env} {live : LiveMap}
    {done done_out : DonePred} {st st_out : RuntimeState}
    (hInv0 : SimInv ctx r env live done st)
    {n : BufferNode} (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym)
    (hLiveNone : live n.sym = none)
    {info : LiveBufInfo} {id : AllocId}
    (_hBkEq : info.rootBacking = .alloc id) (hIdEq : id.id = st.heap.allocs.length)
    (hLenOut : st.heap.allocs.length + 1 ≤ st_out.heap.allocs.length)
    (hInvOut : SimInv ctx r env1 (fun v => if v == n.sym then some info else live v) done_out st_out) :
    let st_exit := { st_out with heap := st_out.heap.freeIfAlive id }
    let done_exit : DonePred := fun v c => if v = n.sym then done v c else done_out v c
    SimInv ctx r env live done_exit st_exit ∧
    st.heap.allocs.length ≤ st_exit.heap.allocs.length := by
  obtain ⟨hFreeLen, hFreeGet⟩ := Heap.freeIfAlive_props st_out.heap id
  exact ⟨SimInv.dropOwned hInv0 hInt hbSym hLiveNone hInvOut (by simp [hFreeLen])
    (fun id' hlt => hFreeGet id' (fun h => by rw [h, hIdEq] at hlt; omega)), by simp [hFreeLen]; omega⟩

/-- Restore `SimInv` after exiting an aliased child's `emitBufferDecl` (no heap free). -/
theorem SimInv.dropAliasView {ctx : SimCtx} {r : LoopRef} {env env1 : Env} {live : LiveMap}
    {done done_out : DonePred} {st st_out : RuntimeState}
    (hInv0 : SimInv ctx r env live done st)
    {n : BufferNode} (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym)
    (hLiveNone : live n.sym = none)
    {info : LiveBufInfo}
    (hLenOut : st.heap.allocs.length ≤ st_out.heap.allocs.length)
    (hInvOut : SimInv ctx r env1 (fun v => if v == n.sym then some info else live v) done_out st_out) :
    let done_exit : DonePred := fun v c => if v = n.sym then done v c else done_out v c
    SimInv ctx r env live done_exit st_out ∧
    st.heap.allocs.length ≤ st_out.heap.allocs.length :=
  ⟨SimInv.dropOwned hInv0 hInt hbSym hLiveNone hInvOut (le_refl _) (fun _ _ => rfl), hLenOut⟩

/-- Every `n ∈ scopeOwnedNodes ap r` is an internal buffer stored at `r` that never escapes `r`. -/
theorem mem_scopeOwnedNodes_props {ctx : SimCtx} {r : LoopRef} {n : BufferNode}
    (_hr : r < ctx.spec.loops.size)
    (hn : n ∈ scopeOwnedNodes ctx.ap r) :
    n ∈ ctx.ap.nodes ∧ IsInternalBuf ctx.spec n.expr ∧ n.expr.sym = n.sym ∧
    ctx.ap.resolved.storeAt n.sym = r ∧ ¬ EscapesScope ctx r n.sym := by
  have hv := ctx.ha.resolved_valid; simp only [scopeOwnedNodes, List.mem_filter] at hn; simp_bool at hn
  obtain ⟨hnMem, ⟨⟨⟨⟨hni, hno⟩, hnc⟩, hProdSome⟩, hStEq⟩⟩ := hn
  obtain ⟨hbMem, hbSym, hfn⟩ := mem_nodes_spec_buf ctx.ha hnMem; have hNV := ctx.ha.nodeValid hbMem (hbSym ▸ hfn)
  have hNotIn : n.expr.sym ∉ ctx.spec.inputs := fun h => by have := hNV.isInput_eq; simp [hni, h] at this
  have hNotOut : n.expr.sym ∉ ctx.spec.outputs := fun h => by have := hNV.isOutput_eq; simp [hno, h] at this
  have hConstNone : n.expr.constant.isNone = true := by have := hNV.isConstant_eq; cases hcb : n.expr.constant <;> simp [hnc, hcb] at this ⊢
  have hInt : IsInternalBuf ctx.spec n.expr := ⟨hbMem, hNotIn, hNotOut, hConstNone, by rw [hbSym, ← ctx.ha.spec_eq]; exact hProdSome⟩
  have hStEq' : ctx.ap.resolved.storeAt n.sym = r := by rw [← hbSym, ← hNV.storeAt_eq, hStEq]
  refine ⟨hnMem, hInt, hbSym, hStEq', ?_⟩
  rintro (hOut | ⟨g, hg, ⟨inp, hinp, hEq⟩, hNotAncR⟩)
  · exact hNotOut (hbSym.symm ▸ hOut)
  · cases hProd : ctx.spec.findProducer? n.expr.sym with
    | none => have := hInt.hasProducer; simp [hProd] at this
    | some f => exact hNotAncR (by rw [← hStEq', ← hbSym]; exact (hv.storeAt_internal_valid n.expr hbMem hNotIn hNotOut hConstNone f hProd).2.2 g hg ⟨inp, hinp, hEq.trans hbSym.symm⟩)

end Slinky.Builder
