/-
Buffer-environment invariant (`CurBufProps`, `isDeclaredBuf`, `ScopeBufEnvOk`) for the concurrent
swap oracle, together with transitions across loop entry (`of_enter`, `enter_child`), loop crops
(`step_loopCrop`, `step_emitCrop`), owned declarations (`step_owned`), fresh bindings (`set_fresh`),
and ghost-environment updates (`change_envRaw`).
-/

module

public import Slinky.Builder.Concurrency.OracleBacking

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `isPendingCrop`, `isDeclaredBuf`, `CurBufProps`, `ScopeBufEnvOk` -/

/-- Whether spec buffer `v` still has a pending loop crop in `remCrops` or `remEmitCrops`. -/
def isPendingCrop (remCrops : List (Var × Nat)) (remEmitCrops : List BufferNode) (v : Var) : Bool :=
  remCrops.any (fun p => p.1 == v) || remEmitCrops.any (fun n => n.sym == v)

/-- Whether spec buffer `v` is declared and in scope at `rCur` given remaining owned declarations
    `remOwned` (a suffix of `sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap rCur)`). -/
def isDeclaredBuf (ctx : SimCtx) (rCur : LoopRef) (remOwned : List BufferNode) (v : Var) : Prop :=
  v ∈ ctx.spec.inputs ∨
  v ∈ ctx.spec.outputs ∨
  (∃ b, ctx.spec.findBuffer? v = some b ∧ b.constant.isSome = true) ∨
  (∃ b, ctx.spec.findBuffer? v = some b ∧ IsInternalBuf ctx.spec b ∧
    ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt v) rCur ∧
    ∀ n ∈ remOwned, n.sym ≠ v)

/-- Invariant on the current descriptor `b` bound at `env.lookupBuf v` for declared buffer `v`. -/
structure CurBufProps (ctx : SimCtx) (N₀ : Nat) (φ : AllocId → Option AllocId)
    (live : LiveMap) (stRaw : RuntimeState) (rCur : LoopRef) (envRaw : Env)
    (pendingCrop : Bool) (v : Var) (b : BufferVal) : Prop where
  hOuterView : OuterBufView ctx N₀ φ live stRaw v b
  hCM : CoordMapInRange b
  hMutMeta : IsMutableRoot ctx v →
    NonBroadcast b ∧ ∀ bn : BufferNode, ctx.ap.findNode? v = some bn → b.rank = bn.expr.dims.length
  hCurDom : IsMutableRoot ctx v →
    (∃ f, ctx.spec.findProducer? v = some f ∧ ctx.spec.loops.Ancestor rCur (ctx.ap.resolved.computeAt f.id)) →
    let s := if pendingCrop then ctx.spec.loops.parentOf rCur else rCur
    ∃ curBox eCurBox, ctx.fp.curBoundsAt s v = some curBox ∧
      evalPureBox ctx.opEnv.exprFns envRaw curBox = .ok eCurBox ∧
      ∀ c : Coord, b.ContainsCoord c → MathBuf.CoordInOptBox eCurBox c

/-- Invariant on the input-use descriptor `b` bound at `env.lookupBuf (inputSymForUse ctx.ap v)`
    for declared buffer `v`. -/
structure InUseBufProps (ctx : SimCtx) (N₀ : Nat) (φ : AllocId → Option AllocId)
    (live : LiveMap) (stRaw : RuntimeState) (v : Var) (b : BufferVal) : Prop where
  hOuterView : OuterBufView ctx N₀ φ live stRaw v b
  hMutMeta : IsMutableRoot ctx v →
    NonBroadcast b ∧ ∀ bn : BufferNode, ctx.ap.findNode? v = some bn → b.rank = bn.expr.dims.length

/-- Buffer-environment invariant at scope `rCur` tracking current descriptors (`v`), consumer input
    descriptors (`inputSymForUse`), and alias-parent backing descriptors (`emitBackingSymForAlias`)
    for every declared buffer `v` whose symbol is accepted by mention predicate `M`. -/
structure ScopeBufEnvOk (ctx : SimCtx) (N₀ : Nat) (φ : AllocId → Option AllocId)
    (live : LiveMap) (stRaw : RuntimeState) (rCur : LoopRef) (env envRaw : Env)
    (remCrops : List (Var × Nat)) (remEmitCrops : List BufferNode) (remOwned : List BufferNode)
    (M : Var → Bool) : Prop where
  hCur : ∀ v, isDeclaredBuf ctx rCur remOwned v → M v = true →
    ∃ b, env.lookupBuf v = some b ∧
      CurBufProps ctx N₀ φ live stRaw rCur envRaw (isPendingCrop remCrops remEmitCrops v) v b
  hInUse : ∀ v, isDeclaredBuf ctx rCur remOwned v → M (inputSymForUse ctx.ap v) = true →
    ∃ b, env.lookupBuf (inputSymForUse ctx.ap v) = some b ∧ InUseBufProps ctx N₀ φ live stRaw v b
  hBack : ∀ v, isDeclaredBuf ctx rCur remOwned v →
    ctx.al.forest.parentOf.any (fun (_, p, _) => p == v) = true →
    M (emitBackingSymForAlias ctx.al v) = true →
    ∃ b, env.lookupBuf (emitBackingSymForAlias ctx.al v) = some b ∧
      OuterBackingProps ctx N₀ φ live stRaw envRaw v b

/-! ### Section 2: Structural Helpers -/

theorem isDeclaredBuf_findBuffer?_isSome {ctx : SimCtx} {rCur : LoopRef} {remOwned : List BufferNode}
    {v : Var} (hd : isDeclaredBuf ctx rCur remOwned v) :
    (ctx.spec.findBuffer? v).isSome = true := by
  have hv := ctx.ha.resolved_valid
  rcases hd with hIn | hOut | ⟨b, hfb, _⟩ | ⟨b, hfb, _, _, _⟩
  · obtain ⟨b, hfb, _⟩ := hv.inputs_valid v hIn; simp [hfb]
  · obtain ⟨b, hfb, _⟩ := hv.outputs_valid v hOut; simp [hfb]
  · simp [hfb]
  · simp [hfb]

theorem isDeclaredBuf_storeAt_anc {ctx : SimCtx} {rCur : LoopRef} {remOwned : List BufferNode}
    {v : Var} (hrCur : rCur < ctx.spec.loops.size) (hd : isDeclaredBuf ctx rCur remOwned v) :
    ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt v) rCur := by
  have hv := ctx.ha.resolved_valid
  rcases hd with hIn | hOut | ⟨b, hfb, hcb⟩ | ⟨_, _, _, hAnc, _⟩
  · obtain ⟨b, hfb, _⟩ := hv.inputs_valid v hIn
    have hM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    rw [← hM.2, hv.storeAt_ext_zero b hM.1 (.inl (hM.2 ▸ hIn))]
    exact loopNest_ancestor_zero hv.tree_wf hrCur
  · obtain ⟨b, hfb, _⟩ := hv.outputs_valid v hOut
    have hM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    rw [← hM.2, hv.storeAt_ext_zero b hM.1 (.inr (.inl (hM.2 ▸ hOut)))]
    exact loopNest_ancestor_zero hv.tree_wf hrCur
  · have hM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    rw [← hM.2, hv.storeAt_ext_zero b hM.1 (.inr (.inr hcb))]
    exact loopNest_ancestor_zero hv.tree_wf hrCur
  · exact hAnc

/-- A buffer `n` owned at `rCur` (`storeAt n.sym = rCur`) has `curBoundsAt rCur n.sym = rawBoundsAt rCur n.sym`. -/
theorem curBoundsAt_eq_rawBoundsAt_of_storeAt {ctx : SimCtx} {rCur : LoopRef}
    (hrCur : rCur < ctx.spec.loops.size) {b : BufferExpr} (hb : b ∈ ctx.spec.buffers)
    (hStEq : ctx.ap.resolved.storeAt b.sym = rCur) :
    ctx.fp.curBoundsAt rCur b.sym = ctx.fp.rawBoundsAt rCur b.sym := by
  have hv := ctx.ha.resolved_valid
  refine fp_curBoundsAt_eq_rawBoundsAt_of_not_slid_anc ctx.hf hrCur hb fun si hSl hAnc => ?_
  have hSV := ctx.hf.slideInfoValid hb hSl
  have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hSV.loopRef_pos) hSV.loopRef_lt
  have hStLe := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLt hSV.loopRef_lt) hSV.storeAt_anc_parent
  have hSiLe := LoopNest.Ancestor_le hv.tree_wf hrCur hAnc
  rw [hStEq] at hStLe
  exact Nat.not_lt_of_le (Nat.le_trans hSiLe hStLe) hParLt

/-- Construct `CurBufProps` for a newly declared owned buffer (`storeAt n.sym = rCur`, `pendingCrop = false`). -/
theorem curBufProps_of_owned {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {rCur : LoopRef} {envRaw : Env}
    {n : BufferNode} {curBuf : BufferVal}
    (hrCur : rCur < ctx.spec.loops.size)
    (hn : n ∈ ctx.ap.nodes) (hStEq : ctx.ap.resolved.storeAt n.sym = rCur)
    (hOuterView : OuterBufView ctx N₀ φ live stRaw n.sym curBuf)
    (hCM : CoordMapInRange curBuf)
    (hMutMeta : IsMutableRoot ctx n.sym →
      NonBroadcast curBuf ∧ ∀ bn : BufferNode, ctx.ap.findNode? n.sym = some bn → curBuf.rank = bn.expr.dims.length)
    (hRawDom : IsMutableRoot ctx n.sym →
      ∃ rawBox eRaw, ctx.fp.rawBoundsAt rCur n.sym = some rawBox ∧
        evalPureBox ctx.opEnv.exprFns envRaw rawBox = .ok eRaw ∧
        ∀ c : Coord, curBuf.ContainsCoord c → MathBuf.CoordInOptBox eRaw c) :
    CurBufProps ctx N₀ φ live stRaw rCur envRaw false n.sym curBuf where
  hOuterView := hOuterView
  hCM := hCM
  hMutMeta := hMutMeta
  hCurDom hMut _ := by
    obtain ⟨hbMem, hbSym, _⟩ := mem_nodes_spec_buf ctx.ha hn
    obtain ⟨rawBox, eRaw, hRB, hEvR, hCont⟩ := hRawDom hMut
    have hEq := curBoundsAt_eq_rawBoundsAt_of_storeAt hrCur hbMem (hbSym ▸ hStEq)
    exact ⟨rawBox, eRaw, by simp only [Bool.false_eq_true, ↓reduceIte]; rw [← hbSym, hEq, hbSym]; exact hRB, hEvR, hCont⟩

/-- Any buffer `v` that has an alias child (`parentOf.any (·.2.1 == v) = true`) has its alias-backing
    symbol `emitBackingSymForAlias ctx.al v` strictly distinct from any buffer `w` cropped at `rCur ≥ 1`
    (either via `loopCrops rCur` or via `loopCropNodes ctx.ap rCur`). -/
private theorem emitBackingSym_ne_croppedBuf {ctx : SimCtx} {rCur : LoopRef}
    (hr1 : 1 ≤ rCur) (hrCur : rCur < ctx.spec.loops.size)
    {v w : Var} {remOwned : List BufferNode}
    (hvDecl : isDeclaredBuf ctx rCur remOwned v)
    (hHasCh : ctx.al.forest.parentOf.any (fun (_, p, _) => p == v) = true)
    (hwCropped : (∃ d, (w, d) ∈ ctx.ap.resolved.loopCrops rCur) ∨
      (∃ n ∈ loopCropNodes ctx.ap rCur, n.sym = w)) :
    emitBackingSymForAlias ctx.al v ≠ w := by
  have hv := ctx.ha.resolved_valid
  have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrCur
  have hwProps : ∃ wb f, ctx.spec.findBuffer? w = some wb ∧ wb ∈ ctx.spec.buffers ∧ wb.sym = w ∧
      w.id < ctx.ap.resolved.baseVarId ∧
      ctx.spec.findProducer? w = some f ∧ ctx.spec.loops.Ancestor rCur (ctx.ap.resolved.computeAt f.id) ∧
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt w) (ctx.spec.loops.parentOf rCur) := by
    rcases hwCropped with ⟨d, hd⟩ | ⟨n, hn, rfl⟩
    · obtain ⟨f, wb, hProd, hfb, _, hCompAnc, hStAnc, _⟩ := (hv.loopCrops_valid rCur hr1 hrCur).2.2 w d hd
      have hwbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
      have hWlt := (mem_buffers_sym_lt_nextVarId hv hwbM.1).1
      exact ⟨wb, f, hfb, hwbM.1, hwbM.2, hwbM.2 ▸ hWlt, hProd, hCompAnc, hStAnc⟩
    · simp only [loopCropNodes, List.mem_filter, Bool.and_eq_true, Bool.not_eq_true'] at hn
      obtain ⟨hbM, hbS, _⟩ := mem_nodes_spec_buf ctx.ha hn.1
      have hB := findNode?_basic ctx.hf (mem_nodes_spec_buf ctx.ha hn.1).2.2
      cases hProd : ctx.spec.findProducer? n.sym with
      | none => rw [ctx.ha.spec_eq, hProd] at hn; simp at hn
      | some f =>
        rw [ctx.ha.spec_eq, hProd] at hn
        have hfM := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1
        have hCompLt := (hv.func_scopes_valid f hfM).2.1
        have hCompAnc := (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hCompLt).mp hn.2.2
        have hStAnc := (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (Nat.lt_trans hParLt hrCur)).mp hn.2.1.2
        exact ⟨n.expr, f, (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbM, hbS⟩, hbM, hbS,
          hbS ▸ (mem_buffers_sym_lt_nextVarId hv hbM).1, rfl, hCompAnc, hB.storeAt_eq ▸ hStAnc⟩
  obtain ⟨wb, f, hfbW, hwbM, hwbSym, hwLtBase, hProdW, hCompAncW, hStAncW⟩ := hwProps
  have hBaseLeNext : ctx.ap.resolved.baseVarId ≤ ctx.ap.resolved.nextVarId := by
    rw [hv.baseVarId_eq, hv.nextVarId_eq]; unfold LoopNest.size; omega
  have hSanInit := ctx.ha.san_init
  have hSanLe := ctx.ha.san_wf.init_le
  have hSanNextLe := ctx.ha.san_next_le
  have hFpGe : ctx.ap.nextVarId ≤ ctx.fp.nextVarId := ctx.hf.nextVarId_ge
  have hAlGe : ctx.fp.nextVarId ≤ ctx.al.nextVarId := ctx.hal.nextVarId_ge
  unfold emitBackingSymForAlias
  cases hExt : extOutAliasBaseSym? ctx.al v with
  | some u =>
    unfold extOutAliasBaseSym? at hExt; simp only [hHasCh, ↓reduceIte] at hExt
    obtain ⟨k, _, hEq⟩ := Option.map_eq_some_iff.mp hExt; subst u
    intro hC; have := congrArg Var.id hC; dsimp only at this; omega
  | none =>
    unfold AliasedPipeline.backingSymForAlias
    cases hSh : ctx.al.forest.sharedSym? v with
    | some sh =>
      have hGe := sharedSym_ge_ap_nextVarId hSh
      dsimp only; intro hC; rw [hC] at hGe; omega
    | none =>
      dsimp only
      by_cases hvw : v = w
      · subst v
        -- `v = w` has a producer `f` with `storeAt w < rCur ≤ computeAt f.id`, and `extOutAliasBaseSym? = none`
        -- while `hHasCh = true` forces `w ∉ outputs`, so `needsUncropped = true`!
        have hwNotOut : w ∉ ctx.spec.outputs := fun hOut => by
          unfold extOutAliasBaseSym? at hExt
          simp only [hHasCh, ↓reduceIte, AliasedPipeline.spec, ctx.ha.spec_eq] at hExt
          obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hOut
          have hIdx : ctx.spec.outputs.idxOf? w = some k := List.idxOf?_eq_some_iff.mpr ⟨hk, hgk, fun j hj hEq =>
            List.pairwise_iff_getElem.mp (List.nodup_append.mp hv.ext_nodup).2.1 j k (Nat.lt_trans hj hk) hk hj (hEq.trans hgk.symm)⟩
          rw [hIdx] at hExt; cases hExt
        have hwNotIn : w ∉ ctx.spec.inputs := fun hIn => by
          obtain ⟨_, _, _, hNoOut⟩ := hv.inputs_valid w hIn
          obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdW
          exact hNoOut f hfM o ho hoEq
        have hwNotConst : wb.constant.isNone = true := by
          cases hcb : wb.constant with
          | none => rfl
          | some _ =>
            obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdW
            exact absurd (hoEq.trans hwbSym.symm) ((hv.buffers_disjoint_args_lets wb hwbM).2.2 (by simp [hcb]) f hfM o ho)
        obtain ⟨wn, hwnF, hwnV⟩ := ctx.ha.nodes_complete wb hwbM
        have hCompNeSt : ctx.ap.resolved.computeAt f.id ≠ wn.storeAt := fun hEq => by
          rw [hwnV.storeAt_eq, hwbSym] at hEq
          have h1 := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLt hrCur) hStAncW
          have hCompLt := (hv.func_scopes_valid f ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdW).1).2.1
          have h2 := LoopNest.Ancestor_le hv.tree_wf hCompLt hCompAncW
          rw [hEq] at h2; exact Nat.not_lt_of_le (Nat.le_trans h2 h1) hParLt
        have hNeeds : wn.needsUncropped = true :=
          hwnV.needsUncropped_iff.mpr ⟨hwbSym.symm ▸ hwNotIn, hwbSym.symm ▸ hwNotOut, hwNotConst,
            f, hwbSym.symm ▸ hProdW, hCompNeSt⟩
        obtain ⟨u, hu⟩ := Option.isSome_iff_exists.mp (hwnV.uncroppedSym_isSome.trans hNeeds)
        have hInSym : (match ctx.al.ap.findNode? w with | some n => if n.needsUncropped then n.uncroppedSym.getD w else w | none => w) = u := by
          change (match ctx.ap.findNode? w with | some n => if n.needsUncropped then n.uncroppedSym.getD w else w | none => w) = u
          have hwnF' : ctx.ap.findNode? w = some wn := hwbSym ▸ hwnF
          rw [hwnF']; dsimp only; rw [hNeeds, hu]; rfl
        have huGe := (ctx.ha.uncropped_disjoint_hoisted wn ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hwnF).1 u hu).1
        intro hC; have hUW : u = w := hInSym.symm.trans hC; rw [hUW] at huGe; omega
      · -- `v ≠ w`: either `v` itself (≠ w) or `u` (≥ san.nextVarId > w.id)
        cases hfn : ctx.ap.findNode? v with
        | none => exact hvw
        | some vn =>
          dsimp only; split
          · cases hu : vn.uncroppedSym with
            | none => exact hvw
            | some u =>
              have huGe := (ctx.ha.uncropped_disjoint_hoisted vn ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn).1 u hu).1
              intro hC; simp only [Option.getD_some] at hC; rw [hC] at huGe; omega
          · exact hvw

/-! ### Section 3: `ScopeBufEnvOk` Combinators -/

theorem ScopeBufEnvOk.mono {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {rCur : LoopRef} {env envRaw : Env}
    {remCrops : List (Var × Nat)} {remEmitCrops remOwned : List BufferNode} {M M' : Var → Bool}
    (h : ScopeBufEnvOk ctx N₀ φ live stRaw rCur env envRaw remCrops remEmitCrops remOwned M)
    (hSub : ∀ v, M' v = true → M v = true) :
    ScopeBufEnvOk ctx N₀ φ live stRaw rCur env envRaw remCrops remEmitCrops remOwned M' where
  hCur v hd hM := h.hCur v hd (hSub v hM)
  hInUse v hd hM := h.hInUse v hd (hSub _ hM)
  hBack v hd hCh hM := h.hBack v hd hCh (hSub _ hM)

/-- Setting a variable `w` disjoint from every declared buffer's `v`, `inputSymForUse`, and
    `emitBackingSymForAlias` preserves `ScopeBufEnvOk`. -/
theorem ScopeBufEnvOk.set_fresh {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {rCur : LoopRef} {env envRaw : Env}
    {remCrops : List (Var × Nat)} {remEmitCrops remOwned : List BufferNode} {M : Var → Bool}
    (h : ScopeBufEnvOk ctx N₀ φ live stRaw rCur env envRaw remCrops remEmitCrops remOwned M)
    {w : Var} (val : RuntimeVal)
    (hNotBuf : ∀ v, isDeclaredBuf ctx rCur remOwned v →
      v ≠ w ∧ inputSymForUse ctx.ap v ≠ w ∧ emitBackingSymForAlias ctx.al v ≠ w) :
    ScopeBufEnvOk ctx N₀ φ live stRaw rCur (env.set w val) envRaw remCrops remEmitCrops remOwned M where
  hCur v hd hM := by
    obtain ⟨b, hLk, hP⟩ := h.hCur v hd hM
    exact ⟨b, by rw [Env.lookupBuf, Env.set_ne env val (hNotBuf v hd).1]; exact hLk, hP⟩
  hInUse v hd hM := by
    obtain ⟨b, hLk, hP⟩ := h.hInUse v hd hM
    exact ⟨b, by rw [Env.lookupBuf, Env.set_ne env val (hNotBuf v hd).2.1]; exact hLk, hP⟩
  hBack v hd hCh hM := by
    obtain ⟨b, hLk, hP⟩ := h.hBack v hd hCh hM
    exact ⟨b, by rw [Env.lookupBuf, Env.set_ne env val (hNotBuf v hd).2.2]; exact hLk, hP⟩

/-- Update ghost scalar environment `envRaw → envRaw'` agreeing on `OkVarAtFoldScope ctx.fp rCur`. -/
theorem ScopeBufEnvOk.change_envRaw {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {rCur : LoopRef} {env envRaw envRaw' : Env}
    {remCrops : List (Var × Nat)} {remEmitCrops remOwned : List BufferNode} {M : Var → Bool}
    (h : ScopeBufEnvOk ctx N₀ φ live stRaw rCur env envRaw remCrops remEmitCrops remOwned M)
    (hrCur : rCur < ctx.spec.loops.size)
    (hAg : ∀ w, OkVarAtFoldScope ctx.fp rCur w → envRaw' w = envRaw w) :
    ScopeBufEnvOk ctx N₀ φ live stRaw rCur env envRaw' remCrops remEmitCrops remOwned M where
  hCur v hd hM := by
    have hv := ctx.ha.resolved_valid
    obtain ⟨b, hLk, hP⟩ := h.hCur v hd hM
    refine ⟨b, hLk, hP.hOuterView, hP.hCM, hP.hMutMeta, fun hMut hProd => ?_⟩
    obtain ⟨curBox, eCurBox, hCB, hEvC, hDom⟩ := hP.hCurDom hMut hProd
    obtain ⟨bExpr, hfb⟩ := Option.isSome_iff_exists.mp (isDeclaredBuf_findBuffer?_isSome hd)
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    set s := if isPendingCrop remCrops remEmitCrops v then ctx.spec.loops.parentOf rCur else rCur
    have hSAnc : ctx.spec.loops.Ancestor s rCur := by
      dsimp only [s]; split
      · by_cases hr0 : rCur = 0
        · subst hr0; exact .refl 0
        · exact .step hr0 (.refl _)
      · exact .refl rCur
    have hSLt := LoopNest.Ancestor_lt_size hv.tree_wf hrCur hSAnc
    obtain ⟨_, curBox', _, hCB', _, _, _, hSafeC, _⟩ := ctx.hf.bounds_complete s hSLt bExpr hbM.1
    rw [hbM.2, hCB, Option.some.injEq] at hCB'; subst curBox'
    have hAgS : ∀ w, OkVarAtFoldScope ctx.fp s w → envRaw' w = envRaw w :=
      fun w hw => hAg w (okVarAtFoldScope_mono ctx.ha.spec_eq hSAnc hw)
    exact ⟨curBox, eCurBox, hCB, (evalPureBox_agreeOn_foldScope hSafeC hAgS).trans hEvC, hDom⟩
  hInUse := h.hInUse
  hBack v hd hCh hM := by
    obtain ⟨b, hLk, hP⟩ := h.hBack v hd hCh hM
    exact ⟨b, hLk, outerBackingProps_env_congr hP hrCur (isDeclaredBuf_storeAt_anc hrCur hd) (isDeclaredBuf_findBuffer?_isSome hd) hAg⟩

/-- Advance `ScopeBufEnvOk` across one `.cropDim buf buf dim tile` step in `loopCrops rCur`. -/
theorem ScopeBufEnvOk.step_loopCrop {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {rCur : LoopRef} {sa : ScopeAnalysis}
    {env envRaw : Env} {buf : Var} {dim : Nat} {restCrops : List (Var × Nat)}
    {remEmitCrops remOwned : List BufferNode} {M MNext : Var → Bool}
    {b : BufferVal} {iv : Interval} {iterVal stepVal : Int}
    (h : ScopeBufEnvOk ctx N₀ φ live stRaw rCur env envRaw ((buf, dim) :: restCrops) remEmitCrops remOwned M)
    (hr1 : 1 ≤ rCur) (hrCur : rCur < ctx.spec.loops.size)
    (hFind : ctx.ap.findScope? rCur = some sa)
    (hCropMem : (buf, dim) ∈ ctx.ap.resolved.loopCrops rCur)
    (hNotInRest : ∀ p ∈ restCrops, p.1 ≠ buf)
    (hNotInEmit : ∀ n ∈ remEmitCrops, n.sym ≠ buf)
    (hLV : envRaw sa.loopVar = some (.int iterVal))
    (hStep : evalPureInt ctx.opEnv.exprFns envRaw sa.step = .ok stepVal)
    (hIvEq : iv.min = iterVal ∧ iv.max = iterVal + stepVal - 1)
    (hLkBuf : env.lookupBuf buf = some b)
    (hMBuf : M buf = true)
    (hSub : ∀ v, MNext v = true → M v = true) :
    ScopeBufEnvOk ctx N₀ φ live stRaw rCur (env.set buf (.buf (b.cropDim dim iv.min iv.max))) envRaw
      restCrops remEmitCrops remOwned MNext := by
  have hv := ctx.ha.resolved_valid
  have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrCur) hrCur
  obtain ⟨_, _, hSaV⟩ := ctx.ha.scopeValid_of_find hr1 hrCur hFind
  obtain ⟨sfi, _, hSfi, _, _⟩ := ctx.hf.scopeFolds_complete rCur hr1 hrCur
  have hPendFalse : isPendingCrop restCrops remEmitCrops buf = false := by
    simp only [isPendingCrop, Bool.or_eq_false_iff, List.any_eq_false, beq_iff_eq]
    exact ⟨hNotInRest, hNotInEmit⟩
  have hPendTrue : isPendingCrop ((buf, dim) :: restCrops) remEmitCrops buf = true := by
    simp [isPendingCrop]
  refine ⟨fun v hd hM => ?_, fun v hd hM => ?_, fun v hd hCh hM => ?_⟩
  · by_cases hEq : v = buf
    · subst v
      obtain ⟨b0, hLk0, hP0⟩ := h.hCur buf hd hMBuf
      rw [hLkBuf, Option.some.injEq] at hLk0; subst b0
      refine ⟨b.cropDim dim iv.min iv.max, by simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?],
        outerBufView_of_cropDim hP0.hOuterView dim iv.min iv.max,
        coordMapInRange_cropDim hP0.hCM dim iv.min iv.max,
        fun hMut => ⟨cropDim_nonBroadcast (hP0.hMutMeta hMut).1 dim iv.min iv.max,
          fun bn hbn => (BufferVal.cropDim_rank b dim iv.min iv.max).trans ((hP0.hMutMeta hMut).2 bn hbn)⟩,
        fun hMut hProd => ?_⟩
      rw [hPendFalse]; simp only [Bool.false_eq_true, ↓reduceIte]
      have hParDom := hP0.hCurDom hMut hProd
      rw [hPendTrue] at hParDom; simp only [↓reduceIte] at hParDom
      obtain ⟨parBox, eParBox, hParB, hEvPar, hDomPar⟩ := hParDom
      obtain ⟨bExpr, hfb⟩ := Option.isSome_iff_exists.mp (isDeclaredBuf_findBuffer?_isSome hd)
      have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
      have hNotIn : bExpr.sym ∉ ctx.spec.inputs := fun hIn => by
        obtain ⟨f, hP, _⟩ := hProd
        obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hP
        obtain ⟨_, _, _, hNoOut⟩ := hv.inputs_valid bExpr.sym hIn
        exact hNoOut f hfM o ho (hoEq.trans hbM.2.symm)
      obtain ⟨rawBox, curBox, hRawB, hCurB, _⟩ := ctx.hf.bounds_complete rCur hrCur bExpr hbM.1
      obtain ⟨parRaw, parBox', hParRaw, hParB', _, _, _, _, hParBnd⟩ :=
        ctx.hf.bounds_complete (ctx.spec.loops.parentOf rCur) hParLt bExpr hbM.1
      rw [hbM.2, hParB, Option.some.injEq] at hParB'; subst parBox'
      obtain ⟨_, piv, _, hpiv, _, hCurEq⟩ :=
        (ctx.hf.bounds_rel_parent rCur hr1 hrCur sa sfi hFind hSfi bExpr hbM.1 parRaw parBox rawBox curBox hParRaw (hbM.2.symm ▸ hParB) hRawB hCurB).tiled_eq dim (hbM.2.symm ▸ hCropMem)
      obtain ⟨oiP, hGetE, hEvPiv⟩ := (evalPureBox_getElem?_ok hEvPar).2 dim piv hpiv
      have hBndPiv := List.all_eq_true.mp (hParBnd hNotIn).2 piv (List.mem_of_getElem? hpiv)
      obtain ⟨pLo, pHi, hOiEq⟩ : ∃ pLo pHi, oiP = (some pLo, some pHi) := by
        rcases piv with ⟨_ | _, _ | _⟩ <;> try (simp [isBoundedInterval] at hBndPiv; done)
        rcases oiP with ⟨_ | lo, _ | hi⟩ <;>
          [simp [evalPureInterval_iff, OptEndpointEval] at hEvPiv;
           simp [evalPureInterval_iff, OptEndpointEval] at hEvPiv;
           simp [evalPureInterval_iff, OptEndpointEval] at hEvPiv;
           exact ⟨lo, hi, rfl⟩]
      subst hOiEq
      have hTileSafe : IntervalSafe (fun _ => True) ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ :=
        ⟨fun _ he => by simp at he; subst he; exact ⟨rfl, rfl, fun _ _ => trivial⟩,
         fun _ he => by simp at he; subst he; exact ⟨by simp [Expr.sub, Expr.add, isPureExpr, hSaV.step_safe.1],
           by simp [Expr.sub, Expr.add, exprHasNoBufField, hSaV.step_safe.2.1], fun _ _ => trivial⟩⟩
      obtain ⟨hEvCur, hIffCur⟩ := evalPureBox_set_intersect hEvPar hpiv hGetE hTileSafe
        (evalTileInterval_ok (td := fun _ => false) (st := {}) hSaV.step_safe.1 hLV hStep).2
      refine ⟨curBox, _, hbM.2 ▸ hCurB, hCurEq.symm ▸ hEvCur, fun coord hCoord => (hIffCur coord).mpr ?_⟩
      obtain ⟨hNb, hRkFn⟩ := hP0.hMutMeta hMut
      obtain ⟨_, b2, _, hfb2, hDimLt2, _⟩ := (hv.loopCrops_valid rCur hr1 hrCur).2.2 buf dim hCropMem
      obtain ⟨bn, hbn, hbnV⟩ := ctx.ha.nodes_complete b2 ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb2).1
      have hDimLtB : dim < b.dims.length := by
        have hRk := hRkFn bn (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb2).2 ▸ hbn)
        rw [hbnV.expr_eq] at hRk; unfold BufferVal.rank at hRk; omega
      have hStr : b.dims[dim].stride ≠ 0 := hNb _ (List.getElem_mem hDimLtB)
      obtain ⟨hC1, hC2⟩ := (cropDim_containsCoord_iff hDimLtB hStr iv.min iv.max coord).mp hCoord
      exact ⟨hDomPar coord hC1, hIvEq.1 ▸ hC2.1, hIvEq.2 ▸ hC2.2⟩
    · obtain ⟨b0, hLk0, hP0⟩ := h.hCur v hd (hSub v hM)
      have hPendEq : isPendingCrop ((buf, dim) :: restCrops) remEmitCrops v = isPendingCrop restCrops remEmitCrops v := by
        simp [isPendingCrop, beq_false_of_ne (Ne.symm hEq)]
      exact ⟨b0, by rw [Env.lookupBuf, Env.set_ne env _ hEq]; exact hLk0, hPendEq ▸ hP0⟩
  · by_cases hEq : inputSymForUse ctx.ap v = buf
    · have hvEq : v = buf := by
        by_contra hNe
        unfold inputSymForUse at hEq
        cases hfn : ctx.ap.findNode? v with
        | none => rw [hfn] at hEq; exact hNe hEq
        | some vn =>
          rw [hfn] at hEq; dsimp only at hEq; split at hEq
          · cases hu : vn.uncroppedSym with
            | none => rw [hu] at hEq; exact hNe hEq
            | some u =>
              simp only [hu, Option.getD_some] at hEq; subst hEq
              obtain ⟨_, b2, _, hfb2, _, _⟩ := (hv.loopCrops_valid rCur hr1 hrCur).2.2 u dim hCropMem
              have hM2 := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb2
              have hUlt := hM2.2 ▸ (mem_buffers_sym_lt_nextVarId hv hM2.1).2
              have huGe := (ctx.ha.uncropped_disjoint_hoisted vn ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn).1 u hu).1
              have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le; omega
          · exact hNe hEq
      subst hvEq
      obtain ⟨b0, hLk0, hP0⟩ := h.hCur v hd hMBuf
      rw [hLkBuf, Option.some.injEq] at hLk0; subst b0
      exact ⟨b.cropDim dim iv.min iv.max, by rw [hEq]; simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?],
        ⟨outerBufView_of_cropDim hP0.hOuterView dim iv.min iv.max, fun hMut =>
          ⟨cropDim_nonBroadcast (hP0.hMutMeta hMut).1 dim iv.min iv.max,
           fun bn hbn => (BufferVal.cropDim_rank b dim iv.min iv.max).trans ((hP0.hMutMeta hMut).2 bn hbn)⟩⟩⟩
    · obtain ⟨b0, hLk0, hV0⟩ := h.hInUse v hd (hSub _ hM)
      exact ⟨b0, by rw [Env.lookupBuf, Env.set_ne env _ hEq]; exact hLk0, hV0⟩
  · have hNe := emitBackingSym_ne_croppedBuf hr1 hrCur hd hCh (.inl ⟨dim, hCropMem⟩)
    obtain ⟨b0, hLk0, hP0⟩ := h.hBack v hd hCh (hSub _ hM)
    exact ⟨b0, by rw [Env.lookupBuf, Env.set_ne env _ hNe]; exact hLk0, hP0⟩

/-- Advance `ScopeBufEnvOk` across one `.cropBuffer n.sym n.sym curBox` (or skipped read-only) step
    of `emitLoopCrops` at scope `rCur`. -/
theorem ScopeBufEnvOk.step_emitCrop {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {rCur : LoopRef} {env envRaw : Env}
    {n : BufferNode} {restEmit : List BufferNode} {remOwned : List BufferNode}
    {M MNext : Var → Bool} {env' : Env}
    (h : ScopeBufEnvOk ctx N₀ φ live stRaw rCur env envRaw [] (n :: restEmit) remOwned M)
    (hr1 : 1 ≤ rCur) (hrCur : rCur < ctx.spec.loops.size)
    (hn : n ∈ loopCropNodes ctx.ap rCur)
    (hNotInRest : ∀ n' ∈ restEmit, n'.sym ≠ n.sym)
    (hSub : ∀ v, MNext v = true → M v = true)
    (hStep :
      (ctx.al.isExtReadOnlyRoot n.sym = true ∧ env' = env) ∨
      (ctx.al.isExtReadOnlyRoot n.sym = false ∧
        ∃ curBox eCurBox b, ctx.fp.curBoundsAt rCur n.sym = some curBox ∧
          evalPureBox ctx.opEnv.exprFns envRaw curBox = .ok eCurBox ∧
          env.lookupBuf n.sym = some b ∧ M n.sym = true ∧
          env' = env.set n.sym (.buf (b.cropBuffer eCurBox)))) :
    ScopeBufEnvOk ctx N₀ φ live stRaw rCur env' envRaw [] restEmit remOwned MNext := by
  have hv := ctx.ha.resolved_valid
  have hPendFalse : isPendingCrop [] restEmit n.sym = false := by
    simp only [isPendingCrop, List.any_nil, Bool.false_or, List.any_eq_false, beq_iff_eq]; exact hNotInRest
  rcases hStep with ⟨hRo, rfl⟩ | ⟨hNotRo, curBox, eCurBox, b, hCurB, hEvCur, hLkN, hMN, rfl⟩
  · -- Read-only root skipped (`env' = env`)
    refine ⟨fun v hd hM => ?_, fun v hd hM => h.hInUse v hd (hSub _ hM), fun v hd hCh hM => h.hBack v hd hCh (hSub _ hM)⟩
    obtain ⟨b0, hLk0, hP0⟩ := h.hCur v hd (hSub v hM)
    by_cases hEq : v = n.sym
    · subst hEq
      have hNotMut : ¬ IsMutableRoot ctx n.sym := fun hMut => by
        have hBuf := isDeclaredBuf_findBuffer?_isSome hd
        have hRootBuf : (ctx.spec.findBuffer? (ctx.al.forest.findRoot n.sym)).isSome = true := by
          obtain ⟨rb, _, hfrb, _⟩ := findRoot_has_node_conc ctx hBuf; simp [hfrb]
        rw [(ctx.isExtReadOnlyRoot_false_iff hRootBuf).mpr hMut] at hRo; cases hRo
      exact ⟨b0, hLk0, hP0.hOuterView, hP0.hCM, fun hM' => absurd hM' hNotMut, fun hM' => absurd hM' hNotMut⟩
    · have hPendEq : isPendingCrop [] (n :: restEmit) v = isPendingCrop [] restEmit v := by
        simp [isPendingCrop, beq_false_of_ne (Ne.symm hEq)]
      exact ⟨b0, hLk0, hPendEq ▸ hP0⟩
  · -- Mutable root cropped (`env' = env.set n.sym (.buf (b.cropBuffer eCurBox))`)
    refine ⟨fun v hd hM => ?_, fun v hd hM => ?_, fun v hd hCh hM => ?_⟩
    · by_cases hEq : v = n.sym
      · subst hEq
        obtain ⟨b0, hLk0, hP0⟩ := h.hCur n.sym hd hMN
        rw [hLkN, Option.some.injEq] at hLk0; subst b0
        refine ⟨b.cropBuffer eCurBox, by simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?],
          outerBufView_of_cropBuffer hP0.hOuterView eCurBox,
          coordMapInRange_cropBuffer hP0.hCM eCurBox,
          fun hMut => ⟨cropBuffer_nonBroadcast (hP0.hMutMeta hMut).1 eCurBox,
            fun bn hbn => (cropBuffer_rank b eCurBox).trans ((hP0.hMutMeta hMut).2 bn hbn)⟩,
          fun hMut _ => ?_⟩
        rw [hPendFalse]; simp only [Bool.false_eq_true, ↓reduceIte]
        obtain ⟨hNb, hRkFn⟩ := hP0.hMutMeta hMut
        have hNMem : n ∈ ctx.ap.nodes := (List.mem_filter.mp hn).1
        obtain ⟨hbM, hbS, hfnN⟩ := mem_nodes_spec_buf ctx.ha hNMem
        obtain ⟨_, curBox', _, hCB', _, hCurLen, _, _, _⟩ := ctx.hf.bounds_complete rCur hrCur n.expr hbM
        rw [hbS, hCurB, Option.some.injEq] at hCB'; subst curBox'
        have hELen : eCurBox.length = b.rank := by
          rw [hRkFn n hfnN, (evalPureBox_eq_ok_iff.mp hEvCur).1, hCurLen]
        have hStr : ∀ (d : Nat) (lo? hi? : Option Int), eCurBox[d]? = some (lo?, hi?) →
            (lo?.isSome || hi?.isSome) = true → (b.dim d).stride ≠ 0 := fun d _ _ hd' _ => by
          have hdB : d < b.dims.length := by have := (List.getElem?_eq_some_iff.mp hd').1; unfold BufferVal.rank at hELen; omega
          simp only [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdB, Option.getD_some]
          exact hNb _ (List.getElem_mem hdB)
        obtain ⟨hCont, _⟩ := cropBuffer_containsCoord_and_backing (le_of_eq hELen) hStr
        exact ⟨curBox, eCurBox, hCurB, hEvCur, fun coord hc => ((hCont coord).mp hc).2⟩
      · obtain ⟨b0, hLk0, hP0⟩ := h.hCur v hd (hSub v hM)
        have hPendEq : isPendingCrop [] (n :: restEmit) v = isPendingCrop [] restEmit v := by
          simp [isPendingCrop, beq_false_of_ne (Ne.symm hEq)]
        exact ⟨b0, by rw [Env.lookupBuf, Env.set_ne env _ hEq]; exact hLk0, hPendEq ▸ hP0⟩
    · by_cases hEq : inputSymForUse ctx.ap v = n.sym
      · have hvEq : v = n.sym := by
          by_contra hNe
          unfold inputSymForUse at hEq
          cases hfn : ctx.ap.findNode? v with
          | none => rw [hfn] at hEq; exact hNe hEq
          | some vn =>
            rw [hfn] at hEq; dsimp only at hEq; split at hEq
            · cases hu : vn.uncroppedSym with
              | none => rw [hu] at hEq; exact hNe hEq
              | some u =>
                simp only [hu, Option.getD_some] at hEq
                obtain ⟨hbM, hbS, _⟩ := mem_nodes_spec_buf ctx.ha (List.mem_filter.mp hn).1
                have hUlt := hbS ▸ (mem_buffers_sym_lt_nextVarId hv hbM).2
                have huGe := (ctx.ha.uncropped_disjoint_hoisted vn ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn).1 u hu).1
                rw [hEq] at huGe
                have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le; omega
            · exact hNe hEq
        subst hvEq
        obtain ⟨b0, hLk0, hP0⟩ := h.hCur n.sym hd hMN
        rw [hLkN, Option.some.injEq] at hLk0; subst b0
        exact ⟨b.cropBuffer eCurBox, by rw [hEq]; simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?],
          ⟨outerBufView_of_cropBuffer hP0.hOuterView eCurBox, fun hMut =>
            ⟨cropBuffer_nonBroadcast (hP0.hMutMeta hMut).1 eCurBox,
             fun bn hbn => (cropBuffer_rank b eCurBox).trans ((hP0.hMutMeta hMut).2 bn hbn)⟩⟩⟩
      · obtain ⟨b0, hLk0, hV0⟩ := h.hInUse v hd (hSub _ hM)
        exact ⟨b0, by rw [Env.lookupBuf, Env.set_ne env _ hEq]; exact hLk0, hV0⟩
    · have hNe := emitBackingSym_ne_croppedBuf hr1 hrCur hd hCh (.inr ⟨n, hn, rfl⟩)
      obtain ⟨b0, hLk0, hP0⟩ := h.hBack v hd hCh (hSub _ hM)
      exact ⟨b0, by rw [Env.lookupBuf, Env.set_ne env _ hNe]; exact hLk0, hP0⟩

/-- Advance `ScopeBufEnvOk` across one complete `emitBufferDecl` for `n` (`remOwned = n :: restOwned`). -/
theorem ScopeBufEnvOk.step_owned {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {rCur : LoopRef} {env env' envRaw : Env}
    {n : BufferNode} {restOwned : List BufferNode} {M MNext : Var → Bool}
    {curBuf inUseBuf backBuf : BufferVal}
    (h : ScopeBufEnvOk ctx N₀ φ live stRaw rCur env envRaw [] [] (n :: restOwned) M)
    (hrCur : rCur < ctx.spec.loops.size)
    (hn : n ∈ scopeOwnedNodes ctx.ap rCur)
    (hSub : ∀ v, MNext v = true → M v = true)
    (hAgOther : ∀ w, w ≠ n.sym → (∀ u, n.uncroppedSym = some u → w ≠ u) →
      (∀ sh, ctx.al.forest.sharedSym? n.sym = some sh → w ≠ sh) →
      (∀ tmp, ctx.al.forest.viewTmpSym? n.sym = some tmp → w ≠ tmp) → env' w = env w)
    (hLkCur : env'.lookupBuf n.sym = some curBuf)
    (hCurP : CurBufProps ctx N₀ φ live stRaw rCur envRaw false n.sym curBuf)
    (hLkInUse : env'.lookupBuf (inputSymForUse ctx.ap n.sym) = some inUseBuf)
    (hInUseV : InUseBufProps ctx N₀ φ live stRaw n.sym inUseBuf)
    (hBackP : ctx.al.forest.parentOf.any (fun (_, p, _) => p == n.sym) = true →
      env'.lookupBuf (emitBackingSymForAlias ctx.al n.sym) = some backBuf ∧
      OuterBackingProps ctx N₀ φ live stRaw envRaw n.sym backBuf) :
    ScopeBufEnvOk ctx N₀ φ live stRaw rCur env' envRaw [] [] restOwned MNext := by
  have hv := ctx.ha.resolved_valid
  have hNMem : n ∈ ctx.ap.nodes := (List.mem_filter.mp hn).1
  have hFr := emitBufferDecl_vars_fresh hrCur hNMem
  have hOtherNe : ∀ v, isDeclaredBuf ctx rCur restOwned v → v ≠ n.sym →
      isDeclaredBuf ctx rCur (n :: restOwned) v ∧
      env' v = env v ∧
      env' (inputSymForUse ctx.ap v) = env (inputSymForUse ctx.ap v) ∧
      env' (emitBackingSymForAlias ctx.al v) = env (emitBackingSymForAlias ctx.al v) := by
    intro v hd hNe
    have hdPrev : isDeclaredBuf ctx rCur (n :: restOwned) v := by
      rcases hd with h1 | h2 | h3 | ⟨b, hfb, hInt, hAnc, hNR⟩
      · exact .inl h1
      · exact .inr (.inl h2)
      · exact .inr (.inr (.inl h3))
      · exact .inr (.inr (.inr ⟨b, hfb, hInt, hAnc, fun n' hn' =>
          (List.mem_cons.mp hn').elim (fun e => e ▸ hNe.symm) (hNR n')⟩))
    obtain ⟨vb, hfbV⟩ := Option.isSome_iff_exists.mp (isDeclaredBuf_findBuffer?_isSome hd)
    have hvbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbV
    have hEnvV : env' v = env v := hAgOther v hNe
      (fun u hu => hvbM.2 ▸ hFr.2.2.2.2.2.2.1 vb hvbM.1 (hvbM.2.symm ▸ hNe) u hu)
      (fun sh hSh => hvbM.2 ▸ (hFr.2.2.2.2.2.2.2.2.2.2.2.1 sh hSh).2.2.2.1 vb hvbM.1)
      (fun tmp hTmp => hvbM.2 ▸ (hFr.2.2.2.2.2.2.2.2.2.2.2.2 tmp hTmp).2.2.2.1 vb hvbM.1)
    have hUncNe : ∀ (vn : BufferNode) (u' : Var), ctx.ap.findNode? v = some vn → vn.uncroppedSym = some u' →
        env' u' = env u' := fun vn u' hvnF hu' => by
      have hvnMem := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hvnF).1
      have hvnFr := emitBufferDecl_vars_fresh hrCur hvnMem
      have hvnSym : vn.sym = v := beq_iff_eq.mp (List.find?_some (p := fun x : BufferNode => x.sym == v) hvnF)
      obtain ⟨nbM, nbS, _⟩ := mem_nodes_spec_buf ctx.ha hNMem
      refine hAgOther u' (fun hEq => hvnFr.2.2.2.2.2.2.1 n.expr nbM (by rw [nbS, hvnSym]; exact hNe.symm) u' hu' (by rw [nbS, hEq]))
        (fun u hu hEq => by
          obtain ⟨i1, hi1, hg1⟩ := List.getElem_of_mem hvnMem
          obtain ⟨i2, hi2, hg2⟩ := List.getElem_of_mem hNMem
          have hIdx := nodup_filterMap_idx_eq ctx.ap.nodes ctx.ha.uncropped_ids_nodup i1 i2 hi1 hi2
            (by rw [hg1, hu']) (by rw [hg2, hu, ← hEq])
          subst hIdx; have hVnEq : vn = n := hg1.symm.trans hg2; exact hNe (hvnSym.symm.trans (congrArg BufferNode.sym hVnEq)))
        (fun sh hSh => (hFr.2.2.2.2.2.2.2.2.2.2.2.1 sh hSh).2.2.2.2.1 vn hvnMem u' hu')
        (fun tmp hTmp => (hFr.2.2.2.2.2.2.2.2.2.2.2.2 tmp hTmp).2.2.2.2.1 vn hvnMem u' hu')
    have hEnvIn : env' (inputSymForUse ctx.ap v) = env (inputSymForUse ctx.ap v) := by
      unfold inputSymForUse
      cases hvn : ctx.ap.findNode? v with
      | none => exact hEnvV
      | some vn =>
        dsimp only; split
        · cases hu' : vn.uncroppedSym with | none => exact hEnvV | some u' => exact hUncNe vn u' hvn hu'
        · exact hEnvV
    have hEnvBk : env' (emitBackingSymForAlias ctx.al v) = env (emitBackingSymForAlias ctx.al v) := by
      unfold emitBackingSymForAlias
      cases hExt : extOutAliasBaseSym? ctx.al v with
      | some extU =>
        unfold extOutAliasBaseSym? at hExt; split at hExt
        · obtain ⟨k, _, hEq⟩ := Option.map_eq_some_iff.mp hExt; subst extU
          exact hAgOther _ (hFr.2.2.2.2.2.2.2.2.2.1 k).1 (hFr.2.2.2.2.2.2.2.2.2.1 k).2
            (fun sh hSh => (hFr.2.2.2.2.2.2.2.2.2.2.2.1 sh hSh).2.2.2.2.2.2.1 k)
            (fun tmp hTmp => (hFr.2.2.2.2.2.2.2.2.2.2.2.2 tmp hTmp).2.2.2.2.2.2.1 k)
        · cases hExt
      | none =>
        unfold AliasedPipeline.backingSymForAlias
        cases hSh' : ctx.al.forest.sharedSym? v with
        | some sh' =>
          exact hAgOther sh' (hFr.2.2.2.2.2.2.2.2.2.2.1 v sh' hSh').1 (hFr.2.2.2.2.2.2.2.2.2.2.1 v sh' hSh').2
            (fun sh hSh => (hFr.2.2.2.2.2.2.2.2.2.2.2.1 sh hSh).2.2.2.2.2.2.2 v hNe sh' hSh')
            (fun tmp hTmp => (hFr.2.2.2.2.2.2.2.2.2.2.2.2 tmp hTmp).2.2.2.2.2.2.2 v sh' hSh')
        | none => exact hEnvIn
    exact ⟨hdPrev, hEnvV, hEnvIn, hEnvBk⟩
  refine ⟨fun v hd hM => ?_, fun v hd hM => ?_, fun v hd hCh hM => ?_⟩
  · by_cases hEq : v = n.sym
    · subst hEq; exact ⟨curBuf, hLkCur, by simpa [isPendingCrop] using hCurP⟩
    · obtain ⟨hdP, hEv, _, _⟩ := hOtherNe v hd hEq
      obtain ⟨b, hLk, hP⟩ := h.hCur v hdP (hSub v hM)
      exact ⟨b, by rw [Env.lookupBuf, hEv]; exact hLk, hP⟩
  · by_cases hEq : v = n.sym
    · subst hEq; exact ⟨inUseBuf, hLkInUse, hInUseV⟩
    · obtain ⟨hdP, _, hEi, _⟩ := hOtherNe v hd hEq
      obtain ⟨b, hLk, hV⟩ := h.hInUse v hdP (hSub _ hM)
      exact ⟨b, by rw [Env.lookupBuf, hEi]; exact hLk, hV⟩
  · by_cases hEq : v = n.sym
    · subst hEq; obtain ⟨hLk, hP⟩ := hBackP hCh; exact ⟨backBuf, hLk, hP⟩
    · obtain ⟨hdP, _, _, hEb⟩ := hOtherNe v hd hEq
      obtain ⟨b, hLk, hP⟩ := h.hBack v hdP hCh (hSub _ hM)
      exact ⟨b, by rw [Env.lookupBuf, hEb]; exact hLk, hP⟩

/-- Enter a child loop `c` (`parentOf c = rCur`) after all crops and owned declarations of `rCur`
    are done (`remCrops = []`, `remEmitCrops = []`, `remOwned = []`), binding `saC.loopVar` to `.int iterVal`. -/
theorem ScopeBufEnvOk.enter_child {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {rCur c : LoopRef} {saC : ScopeAnalysis}
    {env envRaw : Env} {M MBody : Var → Bool} {iterVal : Int}
    (h : ScopeBufEnvOk ctx N₀ φ live stRaw rCur env envRaw [] [] [] M)
    (hc1 : 1 ≤ c) (hcLt : c < ctx.spec.loops.size) (hPar : ctx.spec.loops.parentOf c = rCur)
    (hSaC : ctx.ap.findScope? c = some saC)
    (hSub : ∀ v, MBody v = true → M v = true) :
    ScopeBufEnvOk ctx N₀ φ live stRaw c
      (env.set saC.loopVar (.int iterVal)) (envRaw.set saC.loopVar (.int iterVal))
      (ctx.ap.resolved.loopCrops c) (loopCropNodes ctx.ap c)
      (sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap c)) MBody := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hc1 hcLt hSaC
  have hLvEq : saC.loopVar = ctx.ap.resolved.loopVar c := hScV.loopVar_eq
  have hLvFr := resolved_loopVars_fresh hv hc1 hcLt
  have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt) hcLt
  have hDeclPar : ∀ v, isDeclaredBuf ctx c (sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap c)) v →
      isDeclaredBuf ctx rCur [] v := fun v hd => by
    rcases hd with h1 | h2 | h3 | ⟨b, hfb, hInt, hAnc, hNotOwned⟩
    · exact .inl h1
    · exact .inr (.inl h2)
    · exact .inr (.inr (.inl h3))
    · have hStNeC : ctx.ap.resolved.storeAt v ≠ c := fun hEq => by
        have hM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        obtain ⟨n, hn, hnS⟩ := scopeOwnedNodes_props.2 b hInt (hM.2.symm ▸ hEq)
        have hnSort : n ∈ sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap c) :=
          (List.Perm.mem_iff (List.mergeSort_perm _ _)).mpr hn
        exact hNotOwned n hnSort (hnS.trans hM.2)
      exact .inr (.inr (.inr ⟨b, hfb, hInt, hPar ▸ (LoopNest.Ancestor_parentOf_of_ne hStNeC hAnc).2, fun _ h => by cases h⟩))
  have hLvNeDecl : ∀ v, isDeclaredBuf ctx rCur [] v →
      v ≠ saC.loopVar ∧ inputSymForUse ctx.ap v ≠ saC.loopVar ∧ emitBackingSymForAlias ctx.al v ≠ saC.loopVar := fun v hd => by
    obtain ⟨vb, hfb⟩ := Option.isSome_iff_exists.mp (isDeclaredBuf_findBuffer?_isSome hd)
    have hvbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hVlt := hvbM.2 ▸ (mem_buffers_sym_lt_nextVarId hv hvbM.1).1
    have hSanI := ctx.ha.san_init; have hSanL := ctx.ha.san_wf.init_le; have hSanN := ctx.ha.san_next_le
    have hFpGe : ctx.ap.nextVarId ≤ ctx.fp.nextVarId := ctx.hf.nextVarId_ge
    have hAlGe : ctx.fp.nextVarId ≤ ctx.al.nextVarId := ctx.hal.nextVarId_ge
    have hNeV : v ≠ saC.loopVar := fun hC => by rw [hC, hLvEq] at hVlt; omega
    have hNeIn : inputSymForUse ctx.ap v ≠ saC.loopVar := by
      unfold inputSymForUse; cases hfn : ctx.ap.findNode? v with
      | none => exact hNeV
      | some vn =>
        dsimp only; split
        · cases hu : vn.uncroppedSym with
          | none => exact hNeV
          | some u =>
            have huGe := (ctx.ha.uncropped_disjoint_hoisted vn ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn).1 u hu).1
            intro hC; simp only [Option.getD_some] at hC; rw [hC, hLvEq] at huGe; omega
        · exact hNeV
    have hNeBk : emitBackingSymForAlias ctx.al v ≠ saC.loopVar := by
      unfold emitBackingSymForAlias
      cases hExt : extOutAliasBaseSym? ctx.al v with
      | some extU =>
        unfold extOutAliasBaseSym? at hExt; split at hExt
        · obtain ⟨k, _, hEq⟩ := Option.map_eq_some_iff.mp hExt; subst extU
          intro hC; have := congrArg Var.id hC; rw [hLvEq] at this; dsimp only at this; omega
        · cases hExt
      | none =>
        unfold AliasedPipeline.backingSymForAlias
        cases hSh : ctx.al.forest.sharedSym? v with
        | some sh =>
          have hGe := sharedSym_ge_ap_nextVarId hSh
          dsimp only; intro hC; rw [hC, hLvEq] at hGe; omega
        | none => exact hNeIn
    exact ⟨hNeV, hNeIn, hNeBk⟩
  have hAgPar : ∀ w, OkVarAtFoldScope ctx.fp rCur w → (envRaw.set saC.loopVar (.int iterVal)) w = envRaw w := fun w hw => by
    refine Env.set_ne envRaw _ fun hEq => ?_
    subst hEq; rw [hLvEq] at hw
    rcases hw with hBase | ⟨a, sfiA, mv, _, _, hFA, hOA, hEqV⟩
    · rcases hBase.2.2 with h1 | ⟨anc, _, haLt, haAnc, hEqL⟩ | h3
      · change (ctx.ap.resolved.loopVar c).id < ctx.ap.resolved.baseVarId at h1; omega
      · have hEqA := resolved_loopVars_inj hv hcLt (ctx.ha.spec_eq ▸ haLt) hEqL
        subst hEqA; have h1 := LoopNest.Ancestor_le hv.tree_wf (hPar ▸ hParLt) (ctx.ha.spec_eq ▸ haAnc)
        have hPlt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt; rw [hPar] at hPlt
        exact Nat.not_lt_of_le h1 hPlt
      · change ctx.ap.resolved.nextVarId ≤ (ctx.ap.resolved.loopVar c).id at h3; omega
    · have hGe := (ctx.hf.origMinVars_range sfiA (List.mem_of_find?_eq_some hFA) mv hOA).1
      change ctx.ap.nextVarId ≤ mv.id at hGe
      have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le; have := ctx.ha.san_next_le
      rw [← hEqV] at hGe; omega
  have hPar' := (h.set_fresh (.int iterVal) hLvNeDecl).change_envRaw (hPar ▸ hParLt) hAgPar
  refine ⟨fun v hd hM => ?_, fun v hd hM => hPar'.hInUse v (hDeclPar v hd) (hSub _ hM),
    fun v hd hCh hM => hPar'.hBack v (hDeclPar v hd) hCh (hSub _ hM)⟩
  obtain ⟨b, hLk, hP⟩ := hPar'.hCur v (hDeclPar v hd) (hSub v hM)
  refine ⟨b, hLk, hP.hOuterView, hP.hCM, hP.hMutMeta, fun hMut ⟨f, hProd, hAncC⟩ => ?_⟩
  -- Every buffer declared at `rCur = parentOf c` and produced inside `c` MUST be in `loopCrops c ∪ loopCropNodes ap c`!
  have hPendT : isPendingCrop (ctx.ap.resolved.loopCrops c) (loopCropNodes ctx.ap c) v = true := by
    simp only [isPendingCrop, Bool.or_eq_true, List.any_eq_true, beq_iff_eq]
    rcases hDeclPar v hd with hIn | hOut | ⟨bExpr, hfb, hcb⟩ | ⟨bExpr, hfb, hInt, hStPar, _⟩
    · obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
      obtain ⟨_, _, _, hNoOut⟩ := hv.inputs_valid v hIn
      exact False.elim (hNoOut f hfM o ho hoEq)
    · obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
      obtain ⟨_, d, hdC⟩ := hv.escaping_tiled c hc1 hcLt f hfM hAncC o ho (.inl (hoEq ▸ hOut))
      exact .inl ⟨(o.buffer, d), hdC, hoEq⟩
    · have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
      obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
      exact False.elim ((hv.buffers_disjoint_args_lets bExpr hbM.1).2.2 hcb f hfM o ho (hoEq.trans hbM.2.symm))
    · by_cases hTiled : ∃ p ∈ ctx.ap.resolved.loopCrops c, p.1 = v
      · exact .inl hTiled
      · right
        have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        obtain ⟨bn, hbnF, hbnV⟩ := ctx.ha.nodes_complete bExpr hbM.1
        refine ⟨bn, List.mem_filter.mpr ⟨((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hbnF).1, ?_⟩, hbnV.sym_eq.trans hbM.2⟩
        have hCompLt := (hv.func_scopes_valid f ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.1
        have hnc : bn.isConstant = false := by rw [hbnV.isConstant_eq]; cases h0 : bExpr.constant <;> [rfl; (have := hInt.notConst; simp [h0] at this)]
        have hAncSt : ctx.spec.loops.Ancestor bn.storeAt (ctx.spec.loops.parentOf c) := by
          rw [hbnV.storeAt_eq, hbM.2, hPar]; exact hStPar
        have hNotAny : ((ctx.ap.resolved.loopCrops c).any fun p => p.1 == v) = false :=
          List.any_eq_false.mpr fun p hp => by simp only [beq_iff_eq]; exact fun hEq => hTiled ⟨p, hp, hEq⟩
        simp only [ctx.ha.spec_eq, hbnV.isInput_eq.trans (decide_eq_false hInt.notInput),
          hbnV.isOutput_eq.trans (decide_eq_false hInt.notOutput), hnc,
          (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLt).mpr hAncSt,
          hbnV.sym_eq, hbM.2, hProd, (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hCompLt).mpr hAncC,
          hNotAny, Bool.not_false, Bool.and_true]
  rw [hPendT, hPar]; dsimp only
  have hAncParF : ctx.spec.loops.Ancestor rCur (ctx.ap.resolved.computeAt f.id) :=
    .trans (hPar ▸ .step (Nat.ne_of_gt hc1) (.refl _)) hAncC
  simpa [isPendingCrop] using hP.hCurDom hMut ⟨f, hProd, hAncParF⟩

/-- Initialize `ScopeBufEnvOk` upon entering parallel loop `pm.r` for worker iteration `iterVal`. -/
theorem ScopeBufEnvOk.of_enter {ctx : SimCtx} {sym : Var} {mwE : Expr} {bounds : IntervalExpr}
    {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    {iv : Interval} {iterVal : Int}
    (hLB : evalPureInterval ctx.opEnv.exprFns pm.loopEnvRaw pm.sfi.loopBounds = .ok (some iv.min, some iv.max)) :
    let envW := envPre.set sym (.int iterVal)
    let envRawW := pm.loopEnvRaw.set sym (.int iterVal)
    ScopeBufEnvOk ctx stPre.heap.allocs.length pm.φ pm.live pm.stRaw pm.r envW envRawW
      (ctx.ap.resolved.loopCrops pm.r) (loopCropNodes ctx.ap pm.r)
      (sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap pm.r))
      (stmtMentionsVar · pm.s1Body) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨hSimPar, _⟩ := pm.hInvLoopOfLB iv hLB
  have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt pm.hr1) pm.hrLt) pm.hrLt
  have hValRelBuf : ∀ (w : Var) (bRaw : BufferVal),
      stmtMentionsVar w (.loop sym mwE bounds stepE? pm.s1Body) = true →
      pm.loopEnvRaw.lookupBuf w = some bRaw →
      ∃ bOpt, envPre.lookupBuf w = some bOpt ∧ ValRel pm.φ (.buf bOpt) (.buf bRaw) := fun w bRaw hM hLk => by
    have hVR := pm.hOuterMap.val_rel w hM
    unfold Env.lookupBuf at hLk ⊢
    cases hR : pm.loopEnvRaw w with
    | none => rw [hR] at hLk; cases hLk
    | some rvR =>
      rw [hR] at hLk hVR
      cases rvR with
      | int _ | ptr _ | task _ => simp [RuntimeVal.asBuf?] at hLk
      | buf bR =>
        simp only [Option.bind_some, RuntimeVal.asBuf?, Option.some.injEq] at hLk; subst bR
        cases hO : envPre w with
        | none => rw [hO] at hVR; exact False.elim hVR
        | some rvO =>
          rw [hO] at hVR; dsimp only [ValRel] at hVR
          cases rvO with
          | int _ | ptr _ | task _ => exact False.elim hVR
          | buf bO => exact ⟨bO, rfl, hVR⟩
  have hParBuf : ScopeBufEnvOk ctx stPre.heap.allocs.length pm.φ pm.live pm.stRaw
      (ctx.spec.loops.parentOf pm.r) envPre pm.loopEnvRaw [] [] []
      (stmtMentionsVar · (.loop sym mwE bounds stepE? pm.s1Body)) := by
    refine ⟨fun v hd hM => ?_, fun v hd hM => ?_, fun v hd hCh hM => ?_⟩
    · rcases hd with hIn | hOut | ⟨bExpr, hfb, hcb⟩ | ⟨bExpr, hfb, hInt, hStPar, _⟩
      · obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hIn
        have hiB : i < ctx.inBufs.length := by have := ctx.inBufs_len; omega
        have hInI : ctx.spec.inputs[i]? = some v := by rw [List.getElem?_eq_getElem hi, hgi]
        have hIB : ctx.inBufs[i]? = some ctx.inBufs[i] := List.getElem?_eq_getElem hiB
        obtain ⟨bOpt, hLk, hVR⟩ := hValRelBuf v ctx.inBufs[i] hM (hSimPar.hExtIn i v _ hInI hIB)
        have hBP := outerBackingProps_of_valRel_extIn (live := pm.live) (stRaw := pm.stRaw) (envRaw := pm.loopEnvRaw) (N₀ := stPre.heap.allocs.length) hInI hIB hVR
        refine ⟨bOpt, hLk, hBP.hOuterView, hBP.hCM, hBP.hMutMeta, fun hMut ⟨f, hProd, _⟩ => ?_⟩
        obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
        obtain ⟨_, _, _, hNoOut⟩ := hv.inputs_valid v hIn
        exact False.elim (hNoOut f hfM o ho hoEq)
      · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hOut
        have hjB : j < ctx.outBufs.length := by have := ctx.outBufs_len; omega
        have hOutJ : ctx.spec.outputs[j]? = some v := by rw [List.getElem?_eq_getElem hj, hgj]
        have hOB : ctx.outBufs[j]? = some ctx.outBufs[j] := List.getElem?_eq_getElem hjB
        obtain ⟨curOb, hEO⟩ := hSimPar.hExtOut j v _ hOutJ hOB
        obtain ⟨bOpt, hLk, hVR⟩ := hValRelBuf v curOb hM hEO.env_lookup
        refine ⟨bOpt, hLk, outerBufView_of_valRel_extOut hOutJ hOB hVR hEO.toBase hEO.backing_ok,
          valRel_coordMapInRange hVR hEO.coordMapInRange,
          fun _ => ⟨valRel_nonBroadcast hVR hEO.nonBroadcast, fun bn hbn => by
            have hB := findNode?_basic ctx.hf hbn
            have hfb : ctx.spec.findBuffer? v = some bn.expr :=
              (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hB.expr_mem, hB.expr_sym_eq⟩
            unfold BufferVal.rank; rw [hVR.2.1]; exact hEO.rank_eq.trans (ctx.hOutRank j v bn.expr _ hOutJ hfb hOB)⟩,
          fun _ hProd => by
            obtain ⟨curBox, eCurBox, hCB, hEvC, hIff⟩ := hEO.curDom hProd
            exact ⟨curBox, eCurBox, by simpa [isPendingCrop] using hCB, hEvC, fun c hc =>
              (hIff c).mp (by unfold BufferVal.ContainsCoord at hc ⊢; rwa [← hVR.2.1])⟩⟩
      · obtain ⟨cb, hcbEq⟩ := Option.isSome_iff_exists.mp hcb
        have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        obtain ⟨bOpt, hLk, hVR⟩ := hValRelBuf v (BufferVal.ofConst cb) hM (hbM.2 ▸ hSimPar.hConst bExpr hbM.1 cb hcbEq)
        have hBP := outerBackingProps_of_const (live := pm.live) (stRaw := pm.stRaw) (envRaw := pm.loopEnvRaw) (N₀ := stPre.heap.allocs.length) (hbM.2 ▸ hfb) hcbEq hVR
        refine ⟨bOpt, hLk, hbM.2 ▸ hBP.hOuterView, hBP.hCM, hbM.2 ▸ hBP.hMutMeta, fun hMut ⟨f, hProd, _⟩ => ?_⟩
        obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
        exact False.elim ((hv.buffers_disjoint_args_lets bExpr hbM.1).2.2 hcb f hfM o ho (hoEq.trans hbM.2.symm))
      · have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        obtain ⟨info, hLv⟩ := Option.isSome_iff_exists.mp (pm.hLCPar bExpr hInt (hbM.2.symm ▸ hStPar))
        have hLP := hSimPar.hLiveProps bExpr info (hbM.2 ▸ hfb) hLv
        obtain ⟨bOpt, hLk, hVR⟩ := hValRelBuf v info.curBuf hM (hbM.2 ▸ hLP.hEnvCur)
        have hCurToRoot : ∀ c : Coord, info.curBuf.ContainsCoord c →
            info.curBuf.backing = info.rootBacking ∧ info.rootBuf.ContainsCoord (info.toRoot c) ∧
            info.curBuf.toAllocCoord c = info.rootBuf.toAllocCoord (info.toRoot c) := fun c hc => by
          obtain ⟨h1, h2, h3⟩ := hLP.hCurToFull c hc
          obtain ⟨_, h4, h5⟩ := hLP.hFullToRoot c h2
          exact ⟨h1, h4, h3.trans h5⟩
        refine ⟨bOpt, hLk, hbM.2 ▸ outerBufView_of_valRel_live hSimPar (hbM.2 ▸ hfb) hLv hVR hCurToRoot hLP.hCurBacking,
          valRel_coordMapInRange hVR hLP.hCurCM,
          fun hMut => by
            have hM' := hLP.hMutable (by rw [hLP.hRootSym, hbM.2]; exact hMut.1) (by rw [hLP.hRootSym, hbM.2]; exact hMut.2)
            refine ⟨valRel_nonBroadcast hVR hM'.cur_nonBroadcast, fun bn hbn => ?_⟩
            have hB := findNode?_basic ctx.hf hbn
            have hEq : bn.expr = bExpr := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hB.expr_mem, hB.expr_sym_eq⟩).symm.trans hfb)
            unfold BufferVal.rank; rw [hVR.2.1, hEq]; exact hM'.cur_rank,
          fun hMut hProd => by
            obtain ⟨curBox, eCurBox, hCB, hEvC, hIff, _⟩ := hLP.hCurDom (hbM.2.symm ▸ hProd)
              (by rw [hLP.hRootSym, hbM.2]; exact hMut.1) (by rw [hLP.hRootSym, hbM.2]; exact hMut.2)
            exact ⟨curBox, eCurBox, by simpa [isPendingCrop, hbM.2] using hCB, hEvC, fun c hc =>
              (hIff c).mp (by unfold BufferVal.ContainsCoord at hc ⊢; rwa [← hVR.2.1])⟩⟩
    · -- `hInUse` at parent scope
      rcases hd with hIn | hOut | ⟨bExpr, hfb, hcb⟩ | ⟨bExpr, hfb, hInt, hStPar, _⟩
      · have hInUseEq : inputSymForUse ctx.ap v = v := by
          obtain ⟨bExpr, hfb, _⟩ := hv.inputs_valid v hIn
          have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
          obtain ⟨bn, hbn, hbnV⟩ := ctx.ha.nodes_complete bExpr hbM.1
          have hbn' : ctx.ap.findNode? v = some bn := hbM.2 ▸ hbn
          unfold inputSymForUse; rw [hbn']; simp [show bn.needsUncropped = false by
            cases h0 : bn.needsUncropped <;> [rfl; exact absurd (hbM.2 ▸ hIn) (hbnV.needsUncropped_iff.mp h0).1]]
        obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hIn
        have hiB : i < ctx.inBufs.length := by have := ctx.inBufs_len; omega
        have hInI : ctx.spec.inputs[i]? = some v := by rw [List.getElem?_eq_getElem hi, hgi]
        have hIB : ctx.inBufs[i]? = some ctx.inBufs[i] := List.getElem?_eq_getElem hiB
        obtain ⟨bOpt, hLk, hVR⟩ := hValRelBuf v ctx.inBufs[i] (hInUseEq ▸ hM) (hSimPar.hExtIn i v _ hInI hIB)
        have hBP := outerBackingProps_of_valRel_extIn (live := pm.live) (stRaw := pm.stRaw) (envRaw := pm.loopEnvRaw) (N₀ := stPre.heap.allocs.length) hInI hIB hVR
        exact ⟨bOpt, hInUseEq.symm ▸ hLk, ⟨hBP.hOuterView, hBP.hMutMeta⟩⟩
      · have hInUseEq : inputSymForUse ctx.ap v = v := by
          obtain ⟨bExpr, hfb, _⟩ := hv.outputs_valid v hOut
          have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
          obtain ⟨bn, hbn, hbnV⟩ := ctx.ha.nodes_complete bExpr hbM.1
          have hbn' : ctx.ap.findNode? v = some bn := hbM.2 ▸ hbn
          unfold inputSymForUse; rw [hbn']; simp [show bn.needsUncropped = false by
            cases h0 : bn.needsUncropped <;> [rfl; exact absurd (hbM.2 ▸ hOut) (hbnV.needsUncropped_iff.mp h0).2.1]]
        obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hOut
        have hjB : j < ctx.outBufs.length := by have := ctx.outBufs_len; omega
        have hOutJ : ctx.spec.outputs[j]? = some v := by rw [List.getElem?_eq_getElem hj, hgj]
        have hOB : ctx.outBufs[j]? = some ctx.outBufs[j] := List.getElem?_eq_getElem hjB
        obtain ⟨curOb, hEO⟩ := hSimPar.hExtOut j v _ hOutJ hOB
        obtain ⟨bOpt, hLk, hVR⟩ := hValRelBuf v curOb (hInUseEq ▸ hM) hEO.env_lookup
        exact ⟨bOpt, hInUseEq.symm ▸ hLk, ⟨outerBufView_of_valRel_extOut hOutJ hOB hVR hEO.toBase hEO.backing_ok,
          fun _ => ⟨valRel_nonBroadcast hVR hEO.nonBroadcast, fun bn hbn => by
            have hB := findNode?_basic ctx.hf hbn
            have hfb : ctx.spec.findBuffer? v = some bn.expr :=
              (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hB.expr_mem, hB.expr_sym_eq⟩
            unfold BufferVal.rank; rw [hVR.2.1]; exact hEO.rank_eq.trans (ctx.hOutRank j v bn.expr _ hOutJ hfb hOB)⟩⟩⟩
      · obtain ⟨cb, hcbEq⟩ := Option.isSome_iff_exists.mp hcb
        have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        have hInUseEq : inputSymForUse ctx.ap v = v := by
          obtain ⟨bn, hbn, hbnV⟩ := ctx.ha.nodes_complete bExpr hbM.1
          have hbn' : ctx.ap.findNode? v = some bn := hbM.2 ▸ hbn
          unfold inputSymForUse; rw [hbn']; simp [show bn.needsUncropped = false by
            cases h0 : bn.needsUncropped <;> [rfl; (have := (hbnV.needsUncropped_iff.mp h0).2.2.1; rw [hcbEq] at this; simp at this)]]
        obtain ⟨bOpt, hLk, hVR⟩ := hValRelBuf v (BufferVal.ofConst cb) (hInUseEq ▸ hM) (hbM.2 ▸ hSimPar.hConst bExpr hbM.1 cb hcbEq)
        have hBP := outerBackingProps_of_const (live := pm.live) (stRaw := pm.stRaw) (envRaw := pm.loopEnvRaw) (N₀ := stPre.heap.allocs.length) (hbM.2 ▸ hfb) hcbEq hVR
        exact ⟨bOpt, hInUseEq.symm ▸ hLk, hbM.2 ▸ ⟨hBP.hOuterView, hBP.hMutMeta⟩⟩
      · have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        obtain ⟨info, hLv⟩ := Option.isSome_iff_exists.mp (pm.hLCPar bExpr hInt (hbM.2.symm ▸ hStPar))
        have hLP := hSimPar.hLiveProps bExpr info (hbM.2 ▸ hfb) hLv
        obtain ⟨bOpt, hLk, hVR⟩ := hValRelBuf (inputSymForUse ctx.ap v) info.fullBuf hM (hbM.2 ▸ hLP.hEnvFull)
        exact ⟨bOpt, hLk, ⟨hbM.2 ▸ outerBufView_of_valRel_live hSimPar (hbM.2 ▸ hfb) hLv hVR hLP.hFullToRoot hLP.hFullBacking,
          fun hMut => by
            have hM' := hLP.hMutable (by rw [hLP.hRootSym, hbM.2]; exact hMut.1) (by rw [hLP.hRootSym, hbM.2]; exact hMut.2)
            refine ⟨valRel_nonBroadcast hVR hM'.full_nonBroadcast, fun bn hbn => ?_⟩
            have hB := findNode?_basic ctx.hf hbn
            have hEq : bn.expr = bExpr := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hB.expr_mem, hB.expr_sym_eq⟩).symm.trans hfb)
            unfold BufferVal.rank; rw [hVR.2.1, hEq]; exact hM'.full_rank⟩⟩
    · -- `hBack` at parent scope (when `v` has an alias child)
      rcases hd with hIn | hOut | ⟨bExpr, hfb, hcb⟩ | ⟨bExpr, hfb, hInt, hStPar, _⟩
      · have hBkEq : emitBackingSymForAlias ctx.al v = v := by
          obtain ⟨bExpr, hfb, _⟩ := hv.inputs_valid v hIn
          have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
          obtain ⟨bn, hbn, hbnV⟩ := ctx.ha.nodes_complete bExpr hbM.1
          have hNotOut : v ∉ ctx.spec.outputs := fun hO => (List.nodup_append.mp hv.ext_nodup).2.2 v (List.mem_append_right _ hIn) v hO rfl
          have hExtN : extOutAliasBaseSym? ctx.al v = none := by
            unfold extOutAliasBaseSym?; simp [AliasedPipeline.spec, ctx.ha.spec_eq, List.idxOf?_eq_none_iff.mpr hNotOut]
          have hShN : ctx.al.forest.sharedSym? v = none := Option.eq_none_iff_forall_ne_some.mpr fun _ h0 => by
            obtain ⟨nG, _, _, gv⟩ := ctx.hal.grown_valid v ((ctx.hal.sharedSyms_complete v).mpr (by simp [h0]))
            have hEq := Option.some.inj (gv.findNode.symm.trans (hbM.2 ▸ hbn)); subst hEq
            have := hbnV.isInput_eq; rw [gv.notInput, decide_eq_true_eq.mpr (hbM.2.symm ▸ hIn)] at this; cases this
          unfold emitBackingSymForAlias AliasedPipeline.backingSymForAlias
          rw [hExtN, hShN]; dsimp only; change (match ctx.ap.findNode? v with | some n => if n.needsUncropped then n.uncroppedSym.getD v else v | none => v) = v
          have hbn' : ctx.ap.findNode? v = some bn := hbM.2 ▸ hbn
          rw [hbn']; simp [show bn.needsUncropped = false by
            cases h0 : bn.needsUncropped <;> [rfl; exact absurd (hbM.2 ▸ hIn) (hbnV.needsUncropped_iff.mp h0).1]]
        obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hIn
        have hiB : i < ctx.inBufs.length := by have := ctx.inBufs_len; omega
        have hInI : ctx.spec.inputs[i]? = some v := by rw [List.getElem?_eq_getElem hi, hgi]
        have hIB : ctx.inBufs[i]? = some ctx.inBufs[i] := List.getElem?_eq_getElem hiB
        obtain ⟨bOpt, hLk, hVR⟩ := hValRelBuf v ctx.inBufs[i] (hBkEq ▸ hM) (hSimPar.hExtIn i v _ hInI hIB)
        exact ⟨bOpt, hBkEq.symm ▸ hLk, outerBackingProps_of_valRel_extIn hInI hIB hVR⟩
      · obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hOut
        have hkB : k < ctx.outBufs.length := by have := ctx.outBufs_len; omega
        have hOutK : ctx.spec.outputs[k]? = some v := by rw [List.getElem?_eq_getElem hk, hgk]
        have hOB : ctx.outBufs[k]? = some ctx.outBufs[k] := List.getElem?_eq_getElem hkB
        have hBkEq : emitBackingSymForAlias ctx.al v = ⟨ctx.al.nextVarId + 3 + k⟩ := by
          unfold emitBackingSymForAlias extOutAliasBaseSym?; simp only [hCh, ↓reduceIte, AliasedPipeline.spec, ctx.ha.spec_eq]
          have hIdx : ctx.spec.outputs.idxOf? v = some k := List.idxOf?_eq_some_iff.mpr ⟨hk, hgk, fun j hj hEq =>
            List.pairwise_iff_getElem.mp (List.nodup_append.mp hv.ext_nodup).2.1 j k (Nat.lt_trans hj hk) hk hj (hEq.trans hgk.symm)⟩
          rw [hIdx]; rfl
        obtain ⟨bOpt, hLk, hVR⟩ := hValRelBuf ⟨ctx.al.nextVarId + 3 + k⟩ ctx.outBufs[k] (hBkEq ▸ hM)
          (hSimPar.hExtOutClones k v _ hOutK hOB hCh)
        exact ⟨bOpt, hBkEq.symm ▸ hLk, outerBackingProps_of_valRel_extOut hSimPar hOutK hOB hVR⟩
      · obtain ⟨cb, hcbEq⟩ := Option.isSome_iff_exists.mp hcb
        have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        have hBkEq : emitBackingSymForAlias ctx.al v = v := by
          obtain ⟨bn, hbn, hbnV⟩ := ctx.ha.nodes_complete bExpr hbM.1
          have hNotOut : v ∉ ctx.spec.outputs := fun hO => by
            obtain ⟨b', hfb', hnc', _⟩ := hv.outputs_valid v hO; rw [hfb, Option.some.injEq] at hfb'; subst b'; rw [hcbEq] at hnc'; cases hnc'
          have hExtN : extOutAliasBaseSym? ctx.al v = none := by
            unfold extOutAliasBaseSym?; simp [AliasedPipeline.spec, ctx.ha.spec_eq, List.idxOf?_eq_none_iff.mpr hNotOut]
          have hShN : ctx.al.forest.sharedSym? v = none := Option.eq_none_iff_forall_ne_some.mpr fun _ h0 => by
            obtain ⟨nG, _, _, gv⟩ := ctx.hal.grown_valid v ((ctx.hal.sharedSyms_complete v).mpr (by simp [h0]))
            have hEq := Option.some.inj (gv.findNode.symm.trans (hbM.2 ▸ hbn)); subst hEq
            have := hbnV.isConstant_eq; rw [gv.notConst, hcbEq] at this; cases this
          unfold emitBackingSymForAlias AliasedPipeline.backingSymForAlias
          rw [hExtN, hShN]; dsimp only; change (match ctx.ap.findNode? v with | some n => if n.needsUncropped then n.uncroppedSym.getD v else v | none => v) = v
          have hbn' : ctx.ap.findNode? v = some bn := hbM.2 ▸ hbn
          rw [hbn']; simp [show bn.needsUncropped = false by
            cases h0 : bn.needsUncropped <;> [rfl; (have := (hbnV.needsUncropped_iff.mp h0).2.2.1; rw [hcbEq] at this; simp at this)]]
        obtain ⟨bOpt, hLk, hVR⟩ := hValRelBuf v (BufferVal.ofConst cb) (hBkEq ▸ hM) (hbM.2 ▸ hSimPar.hConst bExpr hbM.1 cb hcbEq)
        exact ⟨bOpt, hBkEq.symm ▸ hLk, hbM.2 ▸ outerBackingProps_of_const (hbM.2 ▸ hfb) hcbEq hVR⟩
      · have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        obtain ⟨info, hLv⟩ := Option.isSome_iff_exists.mp (pm.hLCPar bExpr hInt (hbM.2.symm ▸ hStPar))
        have hLP := hSimPar.hLiveProps bExpr info (hbM.2 ▸ hfb) hLv
        have hExtN : extOutAliasBaseSym? ctx.al v = none := by
          unfold extOutAliasBaseSym?; simp [AliasedPipeline.spec, ctx.ha.spec_eq, List.idxOf?_eq_none_iff.mpr (hbM.2 ▸ hInt.notOutput)]
        by_cases hG : v ∈ ctx.al.forest.wasGrown
        · obtain ⟨shSym, hSh⟩ := Option.isSome_iff_exists.mp ((ctx.hal.sharedSyms_complete v).mp hG)
          have hBkEq : emitBackingSymForAlias ctx.al v = shSym := by
            unfold emitBackingSymForAlias AliasedPipeline.backingSymForAlias; rw [hExtN, hSh]
          obtain ⟨_, _, _, gv⟩ := ctx.hal.grown_valid v hG
          have hSelfR : bExpr.sym = info.rootSym := by rw [hLP.hRootSym, hbM.2, findRoot_of_parentOf?_none gv.unaliased]
          cases hR : hLP.hRoot with
          | extOut _ _ hEO => exact absurd (List.mem_of_getElem? (hSelfR ▸ hEO.output_at)) hInt.notOutput
          | extIn _ _ hEI => exact absurd (List.mem_of_getElem? (hSelfR ▸ hEI.input_at)) hInt.notInput
          | constBuf rb _ hCB =>
            have hEq := Option.some.inj ((hSelfR ▸ hCB.findBuffer).symm.trans (hbM.2 ▸ hfb)); subst rb
            have := hInt.notConst; rw [hCB.constant_eq] at this; cases this
          | internal _ _ _ hIR =>
            obtain ⟨shSym', _, _, hSh', hLkSh, _, _, _, _⟩ := hIR.self_grown hSelfR (hbM.2.symm ▸ hG)
            rw [hbM.2, hSh, Option.some.injEq] at hSh'; subst shSym'
            obtain ⟨bOpt, hLk, hVR⟩ := hValRelBuf shSym info.sharedBuf (hBkEq ▸ hM) hLkSh
            exact ⟨bOpt, hBkEq.symm ▸ hLk, hbM.2 ▸ outerBackingProps_of_valRel_live_shared hSimPar (hbM.2 ▸ hfb) hLv (hbM.2.symm ▸ hG) hVR⟩
        · have hShN : ctx.al.forest.sharedSym? v = none := Option.eq_none_iff_forall_ne_some.mpr fun _ h0 =>
            hG ((ctx.hal.sharedSyms_complete v).mpr (by simp [h0]))
          have hBkEq : emitBackingSymForAlias ctx.al v = inputSymForUse ctx.ap v := by
            unfold emitBackingSymForAlias AliasedPipeline.backingSymForAlias; rw [hExtN, hShN]; rfl
          obtain ⟨bOpt, hLk, hVR⟩ := hValRelBuf (inputSymForUse ctx.ap v) info.fullBuf (hBkEq ▸ hM) (hbM.2 ▸ hLP.hEnvFull)
          exact ⟨bOpt, hBkEq.symm ▸ hLk, hbM.2 ▸ outerBackingProps_of_valRel_live hSimPar (hbM.2 ▸ hfb) hLv (hbM.2.symm ▸ hG) hVR⟩
  have hRes := hParBuf.enter_child (MBody := fun v => stmtMentionsVar v pm.s1Body) (iterVal := iterVal)
    pm.hr1 pm.hrLt rfl pm.hFind (fun v hv => by simp [stmtMentionsVar, hv])
  dsimp only; rw [← pm.hSymEq] at hRes; exact hRes

end Slinky.Builder
